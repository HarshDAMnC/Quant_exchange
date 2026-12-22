"""Strategy 4 - Time Series Analysis + Correlation-based Pairs Trading."""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import engine as E
import time_series as TS
import pairs_trading as PT


st.set_page_config(page_title="Strategy 4 - Time Series & Pairs", layout="wide")
st.title("Strategy 4 — Time Series Analysis & Pairs Trading")
st.caption(
    "Two independent research engines: Box–Jenkins ARIMA forecasting for one stock, and "
    "cointegration-based mean-reversion trades between two stocks. Paper-trading research only."
)


def _symbol(filename: str) -> str:
    match = re.search(r"Equity-(.+?)-EQ", filename, flags=re.IGNORECASE)
    stem = match.group(1) if match else os.path.splitext(os.path.basename(filename))[0]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")[:24] or "STOCK"


def _unique_upload_symbols(files) -> list[str]:
    seen: dict[str, int] = {}
    names = []
    for file in files or []:
        base = _symbol(file.name)
        seen[base] = seen.get(base, 0) + 1
        names.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    return names


def _fmt_pct(value):
    return f"{value:+.2%}" if pd.notna(value) else "n/a"


def _fmt_p(value):
    return f"{value:.4f}" if pd.notna(value) else "n/a"


with st.sidebar:
    st.header("1. Market data")
    files = st.file_uploader(
        "Daily OHLCV CSVs — upload one file per stock",
        type="csv",
        accept_multiple_files=True,
        help="Uses the same NSE / TradingView CSV parser as Strategies 1–3. Date, Open, High, Low and Close are required; Volume is optional.",
    )
    demo = st.selectbox(
        "Or use a synthetic validation universe",
        ["none", "cointegrated pair + independent stocks", "independent random walks (negative control)"],
    )
    upload_symbols = _unique_upload_symbols(files)
    if demo == "cointegrated pair + independent stocks":
        target_options = ["PAIR_A", "PAIR_B", "STOCK_C", "STOCK_D"]
    elif demo == "independent random walks (negative control)":
        target_options = ["STOCK_A", "STOCK_B", "STOCK_C", "STOCK_D"]
    else:
        target_options = upload_symbols or ["Upload a CSV first"]
    target_stock = st.selectbox("Time-series target stock", target_options)

    st.header("2. Box–Jenkins time series")
    ts_window = st.slider("ARIMA estimation window (sessions)", 80, 504, 252, 10)
    max_order = st.select_slider("Maximum AR / MA order p and q", [1, 2, 3], value=2, help="Box–Jenkins identification uses ACF/PACF; the grid compares candidate p and q values after differencing is selected.")
    ts_cost = st.number_input("Single-stock round-trip cost (%)", 0.0, 2.0, 0.20, 0.05) / 100
    min_edge = st.number_input("Minimum forecast edge beyond costs (%)", 0.0, 2.0, 0.10, 0.05) / 100
    max_vol = st.number_input("Maximum annualized volatility for a trade (%)", 10.0, 250.0, 100.0, 5.0) / 100

    st.header("3. Pairs trading")
    pair_window = st.slider("Rolling pair-estimation window", 80, 504, 126, 10)
    test_fraction = st.slider("Out-of-sample test period (%)", 10, 40, 30, 5) / 100
    min_corr = st.slider("Minimum absolute return correlation", 0.20, 0.95, 0.50, 0.05)
    coint_alpha = st.select_slider("Cointegration significance level", [0.01, 0.025, 0.05, 0.10], value=0.05)
    entry_z = st.slider("Entry z-score", 1.0, 3.5, 2.0, 0.1)
    max_exit_z = min(1.0, entry_z - 0.1)
    exit_z = st.slider("Exit z-score", 0.0, max_exit_z, min(0.25, max_exit_z), 0.05)
    min_stop_z = entry_z + 0.1
    stop_z = st.slider("Stop z-score", min_stop_z, 5.0, min(5.0, max(3.0, entry_z + 0.5)), 0.1)
    max_holding = st.slider("Maximum pair holding period (sessions)", 5, 60, 20)
    pair_cost = st.number_input("One-way pair execution cost (%)", 0.0, 1.0, 0.10, 0.025) / 100
    capital = st.number_input("Gross capital per trade / pair (₹)", 1000.0, 10000000.0, 100000.0, 5000.0)
    run = st.button("Run Strategy 4", type="primary", width="stretch")


if run:
    stocks: dict[str, pd.DataFrame] = {}
    load_notes: list[str] = []
    try:
        if demo == "cointegrated pair + independent stocks":
            stocks = PT.make_synthetic_universe("cointegrated", n_days=900, seed=7)
            load_notes.append("Synthetic validation data: PAIR_A / PAIR_B contain a planted mean-reverting relationship; other stocks are independent. Not real prices.")
        elif demo == "independent random walks (negative control)":
            stocks = PT.make_synthetic_universe("independent", n_days=900, seed=11)
            load_notes.append("Synthetic negative control: independent random walks. Not real prices.")
        else:
            if not files:
                st.error("Upload at least one daily CSV or choose a synthetic validation universe.")
                st.stop()
            for file in files:
                df, notes = E.load_ohlcv(file)
                if E.is_intraday(df):
                    raise ValueError(f"{file.name}: Strategy 4 expects daily candles, not intraday bars.")
                name = _symbol(file.name)
                if name in stocks:
                    raise ValueError(f"Two files resolve to the same stock symbol '{name}'. Rename one file so each stock is unique.")
                stocks[name] = df
                load_notes.extend([f"{name}: {note}" for note in notes])

        if target_stock not in stocks:
            target_stock = next(iter(stocks))
        if len(stocks) > 12:
            raise ValueError("For a transparent pair scan, upload at most 12 stocks at a time.")

        ts_output, ts_error = None, None
        ts_backtest, ts_backtest_error = None, None
        try:
            ts_output = TS.analyze_latest(
                stocks[target_stock],
                window=ts_window,
                max_order=max_order,
                round_trip_cost=ts_cost,
                min_edge=min_edge,
                max_annualized_volatility=max_vol,
            )
        except Exception as exc:
            ts_error = str(exc)
        try:
            ts_backtest = TS.walk_forward_backtest(
                stocks[target_stock],
                window=ts_window,
                test_fraction=test_fraction,
                max_order=max_order,
                round_trip_cost=ts_cost,
                min_edge=min_edge,
                max_annualized_volatility=max_vol,
            )
        except Exception as exc:
            ts_backtest_error = str(exc)

        pair_table, pair_error = pd.DataFrame(), None
        if len(stocks) >= 2:
            try:
                pair_table = PT.discover_pairs(
                    stocks,
                    train_fraction=1 - test_fraction,
                    lookback=pair_window,
                    min_correlation=min_corr,
                    coint_alpha=coint_alpha,
                )
            except Exception as exc:
                pair_error = str(exc)
        else:
            pair_error = "Upload at least two stocks to run correlation screening and pairs trading."

        st.session_state["strategy4"] = {
            "stocks": stocks,
            "target_stock": target_stock,
            "ts_output": ts_output,
            "ts_error": ts_error,
            "ts_backtest": ts_backtest,
            "ts_backtest_error": ts_backtest_error,
            "pair_table": pair_table,
            "pair_error": pair_error,
            "load_notes": load_notes,
            "params": {
                "ts_window": ts_window,
                "max_order": max_order,
                "ts_cost": ts_cost,
                "min_edge": min_edge,
                "max_vol": max_vol,
                "pair_window": pair_window,
                "train_fraction": 1 - test_fraction,
                "test_fraction": test_fraction,
                "min_corr": min_corr,
                "coint_alpha": coint_alpha,
                "entry_z": entry_z,
                "exit_z": exit_z,
                "stop_z": stop_z,
                "max_holding": max_holding,
                "pair_cost": pair_cost,
                "capital": capital,
            },
        }
        st.session_state.pop("strategy4_pair_result", None)
    except Exception as exc:
        st.error(str(exc))
        st.stop()


if "strategy4" not in st.session_state:
    st.info(
        "Upload daily CSVs for one or more stocks, choose the stock to forecast, set the two engines' parameters, "
        "and press Run Strategy 4. At least 80 usable sessions are needed for Box–Jenkins ARIMA; pairs trading needs at least two stocks "
        "with sufficient overlapping history."
    )
    st.stop()

S = st.session_state["strategy4"]
stocks = S["stocks"]
params = S["params"]
target = S["target_stock"]
ts = S["ts_output"]
pair_table = S["pair_table"]

for note in S["load_notes"]:
    st.caption("Data note: " + note)

tabs = st.tabs([
    "Time Series — stock forecast",
    "Pairs — correlation & discovery",
    "Pairs — position & decision",
    "Walk-forward evidence",
    "Methodology & input guide",
])


# --------------------------------------------------------------------------- time series
with tabs[0]:
    st.subheader(f"Time Series Analysis — {target}")
    if S["ts_error"]:
        st.warning("Time-series analysis could not run: " + S["ts_error"])
    else:
        latest_close = float(stocks[target]["close"].iloc[-1])
        forecast_pct = float(np.expm1(ts["forecast"]))
        lower_pct = float(np.expm1(ts["lower"]))
        upper_pct = float(np.expm1(ts["upper"]))
        action_color = "green" if ts["action"] == "BUY" else ("red" if ts["action"] == "SELL / SHORT" else "orange")
        st.markdown(f"## :{action_color}[{ts['action']}]")
        st.write(ts["reason"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Next-session forecast", _fmt_pct(forecast_pct))
        c2.metric("95% forecast interval", f"{lower_pct:+.2%} to {upper_pct:+.2%}")
        c3.metric("Selected model", f"ARIMA{ts['order']}")
        c4.metric("Annualized recent volatility", f"{ts['annualized_volatility']:.1%}")

        st.markdown("#### Why did the model make this decision?")
        diagnostics = pd.DataFrame([
            {"Box–Jenkins stage": "Identification: ADF p-value", "Result": _fmt_p(ts["stationarity"]["adf_pvalue"]), "Pass": ts["checks"]["stationarity_passed"]},
            {"Box–Jenkins stage": "Identification: KPSS p-value", "Result": _fmt_p(ts["stationarity"]["kpss_pvalue"]), "Pass": ts["checks"]["stationarity_passed"]},
            {"Box–Jenkins stage": "Estimation: selected ARIMA order", "Result": str(ts["order"]), "Pass": True},
            {"Box–Jenkins stage": f"Diagnostic: Ljung–Box p-value (lag {ts['residual']['ljung_box_lag']})", "Result": _fmt_p(ts["residual"]["ljung_box_pvalue"]), "Pass": ts["checks"]["residuals_look_uncorrelated"]},
            {"Box–Jenkins stage": "Residual shape: Jarque–Bera p-value (informational)", "Result": _fmt_p(ts["residual"]["jarque_bera_pvalue"]), "Pass": True},
            {"Box–Jenkins stage": "Risk: annualized recent volatility", "Result": f"{ts['annualized_volatility']:.1%} / {params['max_vol']:.1%}", "Pass": ts["checks"]["volatility_within_limit"]},
            {"Box–Jenkins stage": "Forecast: interval clears cost + minimum edge", "Result": f"{np.log1p(params['ts_cost'] + params['min_edge']):.4%} minimum log edge", "Pass": ts["action"] != "SKIP"},
        ])
        st.dataframe(diagnostics.set_index("Box–Jenkins stage"), width="stretch")
        st.caption(
            f"Forecast hurdle: round-trip cost {params['ts_cost']:.2%} + minimum extra edge {params['min_edge']:.2%}. "
            "A BUY/SELL requires the entire 95% interval to clear that hurdle; an uncertain or uneconomic forecast becomes SKIP."
        )

        st.markdown("#### Indicative stock position")
        if ts["action"] in {"BUY", "SELL / SHORT"}:
            shares = int(params["capital"] // latest_close)
            side = 1 if ts["action"] == "BUY" else -1
            signed_shares = side * shares
            notional = shares * latest_close
            expected_gross = notional * side * forecast_pct
            estimated_cost = notional * params["ts_cost"]
            expected_net = expected_gross - estimated_cost
            a, b, c, d = st.columns(4)
            a.metric("Indicative shares", f"{signed_shares:+,}")
            b.metric("Reference price (last close)", f"₹{latest_close:,.2f}")
            c.metric("Approx. deployed notional", f"₹{notional:,.0f}")
            d.metric("Forecast P&L after cost", f"₹{expected_net:+,.0f}")
            st.write(
                ("BUY / LONG" if side > 0 else "SELL / SHORT") + f" approximately {shares:,} shares of {target}. "
                f"The forecast implies a gross move of about ₹{expected_gross:+,.0f} on the configured capital, "
                f"before estimated round-trip cost of ₹{estimated_cost:,.0f}."
            )
            st.warning(
                "Share count is an estimate using the last close because the next session's opening price is not yet known. "
                "Recalculate quantity at the actual entry price. Short positions also require a permitted short-selling route."
            )
        else:
            st.info("No directional stock position is recommended. SKIP means the expected move did not clear the statistical, risk and after-cost entry rules.")

        chart = ts["rolling"].tail(250)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.06)
        fig.add_trace(go.Scatter(x=chart.index, y=chart["close"], name="Close", line=dict(width=1.5)), row=1, col=1)
        fig.add_trace(go.Scatter(x=chart.index, y=chart["open"], name="Open", line=dict(width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=chart.index, y=chart["session_return"] * 100, name="Open-to-close log return (%)"), row=2, col=1)
        fig.add_trace(go.Scatter(x=chart.index, y=chart["rolling_mean_20"] * 100, name="20-session mean (%)"), row=2, col=1)
        fig.update_layout(height=570, title="Price and session-return history", margin=dict(t=45))
        fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
        fig.update_yaxes(title_text="Return (%)", row=2, col=1)
        st.plotly_chart(fig, width="stretch")

        acf_fig = make_subplots(rows=1, cols=2, subplot_titles=("ACF", "PACF"))
        lags = np.arange(len(ts["acf"]))
        acf_fig.add_trace(go.Bar(x=lags, y=ts["acf"], name="ACF"), row=1, col=1)
        acf_fig.add_trace(go.Bar(x=lags, y=ts["pacf"], name="PACF"), row=1, col=2)
        acf_fig.update_layout(height=300, showlegend=False, margin=dict(t=45))
        st.plotly_chart(acf_fig, width="stretch")
        st.caption("Box–Jenkins identification: ACF shows total lagged dependence; PACF isolates direct lag relationships. They are inspected on the stationary series to guide candidate AR and MA orders. AIC chooses among converged ARIMA candidates; BIC is shown as a complexity-penalized cross-check.")

        st.markdown("#### Box–Jenkins estimation: ARIMA candidate comparison")
        st.dataframe(ts["candidates"].style.format({"AIC": "{:.2f}", "BIC": "{:.2f}"}, na_rep="—"), width="stretch")
        st.caption(
            f"Identification selected differencing d={ts['order'][1]}. "
            f"ADF/KPSS on the model's stationary input: {ts['stationarity']['interpretation']}. "
            "The lowest-AIC candidate with acceptable residual whiteness is preferred; if none pass, the best-AIC model is shown but the decision gate returns SKIP."
        )


# --------------------------------------------------------------------------- pair discovery
with tabs[1]:
    st.subheader("Correlation map and pair discovery")
    if S["pair_error"]:
        st.warning(S["pair_error"])
    elif len(stocks) < 2:
        st.info("At least two stocks are required.")
    else:
        matrix = PT.correlation_matrix(stocks, end_fraction=params["train_fraction"])
        hm = go.Figure(go.Heatmap(
            z=matrix.values,
            x=matrix.columns,
            y=matrix.index,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            text=np.round(matrix.values, 2),
            texttemplate="%{text}",
            colorbar_title="Return corr.",
        ))
        hm.update_layout(title="Development-sample correlation matrix of daily close-to-close log returns", height=430)
        st.plotly_chart(hm, width="stretch")
        st.caption(
            f"Pair identity is selected using only the first {params['train_fraction']:.0%} of each aligned history. "
            "The later period is held out for walk-forward evaluation."
        )
        if pair_table.empty:
            st.warning("No pair statistics could be calculated. Check that the uploaded files have overlapping dates and enough observations.")
        else:
            display = pair_table.copy()
            display["Correlation"] = display["Correlation"].map(lambda x: f"{x:+.3f}" if pd.notna(x) else "—")
            display["Cointegration p-value"] = display["Cointegration p-value"].map(_fmt_p)
            display["FDR q-value"] = display["FDR q-value"].map(_fmt_p)
            display["Hedge ratio beta"] = display["Hedge ratio beta"].map(lambda x: f"{x:+.3f}" if pd.notna(x) else "—")
            st.dataframe(display.set_index(["Stock A", "Stock B"]), width="stretch")
            eligible_count = int(pair_table["Eligible"].sum())
            st.metric("Pairs passing both discovery tests", f"{eligible_count} / {len(pair_table)}")
            st.info(
                "Correlation is only a screening tool. A pair is eligible only when its return correlation passes the chosen threshold "
                "and its log-price spread passes the Engle–Granger cointegration test after Benjamini–Hochberg multiple-testing adjustment."
            )


# --------------------------------------------------------------------------- selected pair
with tabs[2]:
    st.subheader("Selected pair — current decision and actual stock legs")
    eligible = pair_table[pair_table["Eligible"]] if not pair_table.empty and "Eligible" in pair_table else pd.DataFrame()
    if eligible.empty:
        st.warning("No eligible pair was discovered in the development sample. The system will not force a pair trade.")
    else:
        labels = [f"{row['Stock A']} / {row['Stock B']}" for _, row in eligible.iterrows()]
        selected_label = st.selectbox("Choose a pair discovered in the development sample", labels)
        selected_row = eligible.iloc[labels.index(selected_label)]
        stock_a_name, stock_b_name = selected_row["Stock A"], selected_row["Stock B"]
        current_position = st.selectbox(
            "Your existing paper position",
            ["FLAT", "LONG_SPREAD", "SHORT_SPREAD"],
            help="Use FLAT when no pair position is open. This lets the decision engine distinguish a new entry from HOLD or EXIT.",
        )
        bars_held = st.number_input("Sessions already held (if a position is open)", 0, 500, 0, 1)
        if st.button("Analyse pair and run its walk-forward backtest", type="primary", width="stretch"):
            try:
                signal = PT.latest_pair_signal(
                    stocks[stock_a_name], stocks[stock_b_name],
                    lookback=params["pair_window"],
                    min_correlation=params["min_corr"],
                    coint_alpha=params["coint_alpha"],
                    entry_z=params["entry_z"],
                    exit_z=params["exit_z"],
                    stop_z=params["stop_z"],
                    max_holding_days=params["max_holding"],
                    current_position=current_position,
                    bars_held=int(bars_held),
                )
                signal["development_fdr_qvalue"] = float(selected_row["FDR q-value"])
                backtest = PT.walk_forward_pairs_backtest(
                    stocks[stock_a_name], stocks[stock_b_name],
                    train_fraction=params["train_fraction"],
                    lookback=params["pair_window"],
                    min_correlation=params["min_corr"],
                    coint_alpha=params["coint_alpha"],
                    entry_z=params["entry_z"],
                    exit_z=params["exit_z"],
                    stop_z=params["stop_z"],
                    max_holding_days=params["max_holding"],
                    one_way_cost=params["pair_cost"],
                )
                st.session_state["strategy4_pair_result"] = {
                    "label": selected_label,
                    "stock_a": stock_a_name,
                    "stock_b": stock_b_name,
                    "signal": signal,
                    "backtest": backtest,
                }
            except Exception as exc:
                st.error(f"Pair analysis could not complete: {exc}")

        pair_result = st.session_state.get("strategy4_pair_result")
        if pair_result and pair_result["label"] == selected_label:
            signal = pair_result["signal"]
            backtest = pair_result["backtest"]
            direction_color = "green" if signal["action"].startswith(("LONG", "SHORT", "HOLD", "REVERSE")) else "orange"
            st.markdown(f"### :{direction_color}[{signal['action']}]")
            st.write(signal["reason"])
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rolling return correlation", f"{signal['correlation']:+.3f}")
            c2.metric("Current cointegration p-value", _fmt_p(signal["coint_pvalue"]))
            c3.metric("Hedge ratio β", f"{signal['beta']:+.3f}")
            c4.metric("Current spread z-score", f"{signal['zscore']:+.2f}")
            st.write(
                f"Spread model: ln({stock_a_name}) = alpha + beta * ln({stock_b_name}) + residual. "
                f"Current spread = {signal['current_spread']:+.5f}; training spread mean = "
                f"{signal['spread_mean']:+.5f}; training spread standard deviation = {signal['spread_std']:.5f}."
            )
            st.write(
                f"Development-sample FDR-adjusted q-value: {signal['development_fdr_qvalue']:.4f}. "
                f"Current pair eligibility: {'PASS' if signal['eligible'] else 'FAIL'}."
            )

            if signal["action"].startswith("HOLD "):
                st.info(
                    f"{signal['action']}: maintain the existing two-leg position. "
                    "Use the hedge ratio and share quantities from the original entry; the newly estimated rolling beta "
                    "is a diagnostic, not an instruction to rebalance an already-open trade."
                )
            elif signal["position"] != 0:
                side = int(signal["position"])
                plan = PT.position_plan(
                    side,
                    signal["beta"],
                    signal["current_price_a"],
                    signal["current_price_b"],
                    params["capital"],
                )
                leg_a_action = "BUY" if plan["shares_a"] > 0 else ("SHORT" if plan["shares_a"] < 0 else "NO LEG")
                leg_b_action = "BUY" if plan["shares_b"] > 0 else ("SHORT" if plan["shares_b"] < 0 else "NO LEG")
                a, b, c, d = st.columns(4)
                a.metric(f"{leg_a_action} {stock_a_name}", f"{abs(plan['shares_a']):,} shares")
                b.metric(f"{leg_b_action} {stock_b_name}", f"{abs(plan['shares_b']):,} shares")
                c.metric("Planned gross notional", f"₹{plan['planned_gross_notional']:,.0f}")
                d.metric("Unused capital", f"₹{plan['unused_capital']:,.0f}")
                if plan["shares_a"] == 0 or plan["shares_b"] == 0:
                    st.warning(
                        "The configured capital is too small to form both legs in whole shares. "
                        "Increase the capital input; this displayed signal is not an executable two-leg position at the current budget."
                    )
                else:
                    st.write(
                        f"Position interpretation: {plan['direction']} means "
                        f"{leg_a_action} {abs(plan['shares_a']):,} {stock_a_name} shares "
                        f"and {leg_b_action} {abs(plan['shares_b']):,} {stock_b_name} shares. "
                        f"The hedge ratio beta={signal['beta']:.3f} sets the relative dollar exposure; "
                        "gross capital is split approximately in the ratio 1 : |beta|."
                    )
                st.warning(
                    "Share quantities use the latest closing prices and are rounded down to whole shares. "
                    "Actual quantities must be recalculated at execution prices. Short legs require an available and permitted borrowing/short-selling facility."
                )
            else:
                st.info("The current decision does not open or maintain a pair position. No new share quantities are proposed.")

            metrics = backtest["metrics"]
            st.markdown("#### Out-of-sample pair backtest")
            a, b, c, d, e = st.columns(5)
            a.metric("Closed trades", f"{metrics['trades']}")
            b.metric("Trade win rate", f"{metrics['win_rate']:.1%}" if pd.notna(metrics["win_rate"]) else "n/a")
            c.metric("Total return", f"{metrics['total_return']:+.1%}")
            d.metric("Sharpe (daily)", f"{metrics['sharpe']:.2f}" if pd.notna(metrics["sharpe"]) else "n/a")
            e.metric("Maximum drawdown", f"{metrics['max_drawdown']:.1%}")
            st.caption(
                f"Development: {metrics['development_start']} to {metrics['development_end']}. "
                f"Test: {metrics['test_start']} to {metrics['test_end']} ({metrics['test_sessions']} signal sessions). "
                "Returns use next-session open-to-open prices after the close-time signal; costs are applied on position changes."
            )
            daily = backtest["daily"]
            zfig = go.Figure()
            zfig.add_trace(go.Scatter(x=daily.index, y=daily["zscore"], name="Spread z-score"))
            zfig.add_hline(y=params["entry_z"], line_dash="dash", line_color="red", annotation_text="short entry")
            zfig.add_hline(y=-params["entry_z"], line_dash="dash", line_color="green", annotation_text="long entry")
            zfig.add_hline(y=params["exit_z"], line_dash="dot", annotation_text="exit band")
            zfig.add_hline(y=-params["exit_z"], line_dash="dot")
            zfig.add_hline(y=params["stop_z"], line_dash="dash", line_color="gray", annotation_text="stop")
            zfig.add_hline(y=-params["stop_z"], line_dash="dash", line_color="gray")
            zfig.update_layout(title="Walk-forward spread z-score", height=350, margin=dict(t=45))
            st.plotly_chart(zfig, width="stretch")
            eq = go.Figure(go.Scatter(x=daily.index, y=daily["equity"], name="Net equity"))
            eq.add_hline(y=1.0, line_dash="dash")
            eq.update_layout(title="Cumulative pair strategy equity (1.0 = starting capital)", height=300, margin=dict(t=45))
            st.plotly_chart(eq, width="stretch")
            if not backtest["trades"].empty:
                st.write("Closed trades (net of entry and exit cost):")
                st.dataframe(backtest["trades"].style.format({
                    "entry_zscore": "{:+.2f}",
                    "exit_zscore": "{:+.2f}",
                    "beta": "{:+.3f}",
                    "net_return": "{:+.2%}",
                }, na_rep="—"), width="stretch")
            else:
                st.info("No pair trades were opened in the held-out period. That is a valid result; the strategy should not manufacture trades.")
        else:
            st.info("Select a discovered pair and press Analyse pair and run its walk-forward backtest to calculate the current signal, leg quantities and out-of-sample performance.")


# --------------------------------------------------------------------------- walk-forward evidence
with tabs[3]:
    st.subheader("Out-of-sample evidence — not just a signal")
    if S["ts_backtest_error"]:
        st.warning("Time-series backtest unavailable: " + S["ts_backtest_error"])
    elif S["ts_backtest"] is not None:
        m = S["ts_backtest"]["metrics"]
        a, b, c, d = st.columns(4)
        a.metric("Forecast MAE", f"{m['mae']:.4%}")
        b.metric("Zero-forecast baseline MAE", f"{m['zero_forecast_mae']:.4%}")
        c.metric("Directional accuracy", f"{m['directional_accuracy']:.1%}")
        d.metric("Traded sessions", f"{m['traded_sessions']}")
        e, f, g, h = st.columns(4)
        e.metric("Net strategy return", f"{m['total_return']:+.1%}")
        f.metric("Sharpe (daily)", f"{m['sharpe']:.2f}" if pd.notna(m["sharpe"]) else "n/a")
        g.metric("Maximum drawdown", f"{m['max_drawdown']:.1%}")
        h.metric("Trade win rate", f"{m['win_rate']:.1%}" if pd.notna(m["win_rate"]) else "n/a")
        st.caption(
            f"ARIMA{m['order']} was identified using the development segment only. "
            f"Each test forecast is re-estimated on earlier data only; p, d and q are not retuned on test observations. "
            f"Test: {m['test_start']} to {m['test_end']}."
        )
        result = S["ts_backtest"]["daily"]
        f = go.Figure()
        f.add_trace(go.Scatter(x=result.index, y=result["forecast"] * 100, name="Forecast (%)"))
        f.add_trace(go.Scatter(x=result.index, y=result["actual"] * 100, name="Actual open-to-close log return (%)", opacity=0.7))
        f.update_layout(title="Time-series forecasts vs realised next-session returns", height=360, margin=dict(t=45))
        st.plotly_chart(f, width="stretch")
        st.dataframe(result[["forecast", "lower", "upper", "actual", "action", "net_return"]].tail(30).style.format({
            "forecast": "{:+.3%}", "lower": "{:+.3%}", "upper": "{:+.3%}",
            "actual": "{:+.3%}", "net_return": "{:+.3%}",
        }, na_rep="—"), width="stretch")
    else:
        st.info("Time-series backtest is not available for this file.")

    pair_result = st.session_state.get("strategy4_pair_result")
    if pair_result:
        st.markdown("#### Pairs-trading evidence")
        pm = pair_result["backtest"]["metrics"]
        st.write(f"Selected pair: {pair_result['label']}")
        st.write(
            f"{pm['trades']} completed trades; mean trade return "
            f"{_fmt_pct(pm['average_trade_return'])}; mean holding period "
            f"{pm['average_holding_days']:.1f} sessions; total return {pm['total_return']:+.1%}."
        )
    else:
        st.caption("Run a selected-pair analysis in the Pairs — position & decision tab to populate its held-out trade record.")


# --------------------------------------------------------------------------- methodology
with tabs[4]:
    st.markdown("""
### What to upload

- Upload one daily CSV per stock. The same NSE and TradingView OHLCV formats accepted by Strategies 1–3 are accepted here.
- Required columns: Date/Time, Open, High, Low and Close. Volume is optional.
- Choose one uploaded stock for the individual time-series forecast. Upload at least two stocks to enable pair discovery.
- Use consistent data sources, date conventions and corporate-action adjustments across stocks. Pair calculations use only dates shared by both stocks.

### Engine A — Time Series Analysis

The model uses each completed session's **open-to-close log return**, ln(Close / Open). A signal is formed after session t closes; it forecasts session t+1's open-to-close return, enters at t+1's open and exits at t+1's close. This aligns the forecast target with a tradable execution window.

**The Box–Jenkins cycle is implemented explicitly:**

1. **Identification — stationarity and differencing.** Run ADF (unit-root null) and KPSS (stationarity null) on the return series. Use d=0 only when both support stationarity. Otherwise test the first difference and use d=1 only when both tests support stationarity. If the tests remain inconclusive, a model can be fitted for inspection but the stationarity gate forces SKIP.
2. **Identification — p and q.** Inspect ACF/PACF on the stationary input. Compare a bounded p/q grid (user sets maximum order) rather than assuming ARMA(1,1) is always correct.
3. **Estimation.** Fit ARIMA(p,d,q) candidates by maximum likelihood. Prefer the lowest-AIC converged candidate with acceptable residual whiteness and report BIC as a second complexity-aware comparison.
4. **Diagnostic checking.** Apply the Ljung–Box test to fitted residuals. Residual autocorrelation is a reason to SKIP. Jarque–Bera is displayed as an informational residual-shape diagnostic; non-normal financial returns do not automatically invalidate every forecast.
5. **Forecasting.** Produce a one-session-ahead return forecast and 95% prediction interval.
6. **Decision.** BUY / SELL-SHORT only when stationarity and residual checks pass, volatility is within the user's cap, and the complete 95% prediction interval clears configured round-trip costs plus the minimum edge. Otherwise SKIP.

The AR component uses past observations; the MA component uses past innovations / forecast errors. ADF/KPSS and residual checks assess whether the fitted model is sufficiently well behaved to be considered for a trade; they are not bullish/bearish votes.

### Engine B — Correlation-based Pairs Trading

1. Calculate pairwise correlations of daily close-to-close log returns on the development sample.
2. For every candidate pair, run the Engle-Granger cointegration test on log-price levels. Apply Benjamini-Hochberg FDR correction across the tested pairs.
3. For an eligible pair, estimate ln(A) = alpha + beta * ln(B) + spread on the preceding rolling window.
4. Calculate the current spread z-score using the training-window spread mean and standard deviation. The current close is not included in those fitted statistics.
5. Enter at the next open: z >= +entry -> SHORT SPREAD; z <= -entry -> LONG SPREAD. Exit near the mean, at the stop boundary, if eligibility fails, or when the maximum holding period is reached.
6. The pair backtest discovers the pair in the initial development segment, then re-estimates hedge ratio and spread statistics using only preceding observations during the held-out test period.

For positive beta, LONG SPREAD means buy A and short beta-weighted B; SHORT SPREAD means short A and buy beta-weighted B. The displayed quantities split gross capital in the ratio 1 : |beta|, then round share counts down to whole shares. A short leg requires a permitted borrowing/short-selling facility.

### What the two outputs mean

A Time Series BUY is a directional long position in one stock. A Pairs LONG SPREAD is a relative-value position: long one leg and short the hedge leg. They are deliberately not combined into one score because they answer different questions.

### Validation and limitations

- The first chronological segment is used for model/pair discovery; the later segment is held out.
- Box–Jenkins differencing and p/q orders are identified on development data; test forecasts use only earlier observations and do not retune orders on the test set. Pair hedge ratios and z-score reference statistics use only data before the signal close.
- Time-series backtest assumes next-open entry and same-session close exit. Pairs backtest assumes next-open execution and measures open-to-open returns for each held interval. Both deduct configured costs.
- Correlation is not cointegration; cointegration is not a guarantee that a spread will revert. Both can break under structural changes.
- ARIMA forecasts on daily returns are often weak. If diagnostics fail, confidence intervals are wide, or the move does not clear costs, SKIP is the intended result.
- Results are historical research estimates, not proof of a persistent edge or a promise of future profits. Short-sale availability, financing, taxes, actual slippage and market impact may differ from the configured assumptions.
""")
