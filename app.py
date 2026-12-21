"""Streamlit front-end.   Run:  streamlit run app.py"""
import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import engine as E
import inference as INF

st.set_page_config(page_title="Algo Lab - take / skip", layout="wide")
st.title("Algo Lab - should I take this trade?")
st.caption("Paper-trading research tool. Candlestick patterns + SMA/EMA + support/resistance on 1D / 1W (and optional 1H / 30m) "
           "-> 5 ML models, walk-forward validated. Not investment advice.")

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1. Data")
    up = st.file_uploader("Daily OHLC CSV (NSE download or TradingView export)", type="csv")
    use_sample = st.checkbox("...or use the bundled Reliance sample", value=up is None)
    with st.expander("Optional intraday files (TradingView export)"):
        up_h1 = st.file_uploader("1 hour CSV", type="csv", key="h1")
        up_m30 = st.file_uploader("30 minute CSV", type="csv", key="m30")
    st.header("2. Trade definition")
    direction = st.radio("Direction", ["long", "short"], horizontal=True)
    c1, c2 = st.columns(2)
    tp = c1.number_input("Target %", 1.0, 50.0, 10.0, 0.5) / 100
    sl = c2.number_input("Stop-loss %", 1.0, 50.0, 10.0, 0.5) / 100
    horizon = st.slider("Max holding period (trading days)", 10, 60, 30)
    cost = st.number_input("Round-trip cost %", 0.0, 2.0, 0.20, 0.05) / 100
    thr = st.slider("Take trade if P(win) >=", 0.40, 0.80, 0.55, 0.01,
                    help="With a 1:1 target/stop, break-even win-rate is ~50% before costs.")
    st.header("3. Neural net")
    epochs = st.select_slider("Epochs (gradient descent)", [1000, 2000, 5000, 10000, 20000], value=10000)
    l2 = st.select_slider("L2 weight decay", [0.01, 0.03, 0.1, 0.3], value=0.1)
    st.header("4. Checks")
    perms = st.select_slider("Significance test shifts", [0, 15, 30, 60], value=30)
    run = st.button("Train & analyse", type="primary", width="stretch")


def _load(f, name):
    df, notes = E.load_ohlcv(f)
    for n in notes:
        st.warning(f"{name}: {n}")
    return df


if run:
    try:
        src = up if up is not None else ("sample_data/Quote-Equity-RELIANCE-EQ-11-12-2025-11-12-2026.csv" if use_sample else None)
        if src is None:
            st.error("Upload a CSV or tick the sample box."); st.stop()
        daily = _load(src, "Daily")
        intr = {}
        if up_h1: intr["h1"] = _load(up_h1, "1H")
        if up_m30: intr["m30"] = _load(up_m30, "30m")
        cfg = E.Config(direction=direction, tp=tp, sl=sl, horizon=horizon, cost=cost, threshold=thr,
                       epochs=epochs, l2=l2, null_perms=perms)
        bar = st.progress(0.0, text="Starting...")
        res = E.run_pipeline(daily, intr, cfg, progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
        bar.empty()
        st.session_state["res"] = res
    except Exception as ex:  # surface readable errors
        st.error(str(ex)); st.stop()

res = st.session_state.get("res")
if res is None:
    st.info("Upload a CSV (or tick the sample), set your trade rules and press **Train & analyse**.")
    st.stop()

cfg, v, ds = res.cfg, res.verdict, res.dataset
daily = ds.daily
plan = E.trade_plan(res)
tab_v, tab_tf, tab_ch, tab_m, tab_hld, tab_f, tab_h = st.tabs(
    ["Verdict", "Timeframes", "Chart", "Models", "Final holdout", "What drives it", "Method & caveats"])

# --------------------------------------------------------------------------- verdict
with tab_v:
    color = {"TAKE": "green", "SKIP": "red"}.get(v["action"], "orange")
    st.markdown(f"## :{color}[{v['action']}]  - {cfg.direction} {daily.index[-1].date()} close {daily.close.iloc[-1]:,.2f}")
    st.write(v["reason"] + ".")
    a, b, c, d = st.columns(4)
    a.metric(f"P(win) - {res.best.split(' (')[0]}", f"{v['p_best']:.1%}")
    b.metric("Ensemble mean P(win)", f"{v['p_mean']:.1%}")
    c.metric("Models >= threshold", f"{v['votes']} / {v['n_models']}")
    d.metric("Threshold", f"{cfg.threshold:.0%}")
    st.subheader("Trade plan (if you take it)")
    p1, p2, p3 = st.columns(3)
    p1.metric("Entry (next open, ref. last close)", f"{plan['ref_price']:,.2f}")
    p2.metric(f"Target (+{cfg.tp:.0%})" if cfg.direction == "long" else f"Target (-{cfg.tp:.0%})", f"{plan['tp']:,.2f}")
    p3.metric(f"Stop (-{cfg.sl:.0%})" if cfg.direction == "long" else f"Stop (+{cfg.sl:.0%})", f"{plan['sl']:,.2f}")
    for n in plan["notes"]:
        st.write("- " + n)
    st.subheader("Live probability by model")
    st.dataframe(pd.DataFrame({"P(win)": res.live_proba}).style.format("{:.1%}"), width="stretch")
    oc = plan["outcome_counts"]
    st.caption("Historical outcomes of every possible entry in this file: " +
               ", ".join(f"{k}: {int(x)}" for k, x in oc.items()))
    for n in res.notes:
        st.caption("note: " + n)

# --------------------------------------------------------------------------- timeframes
with tab_tf:
    st.write("Each timeframe is scored from: close vs EMA-mid, EMA-fast vs EMA-mid, close vs SMA-mid, RSI > 50, MACD histogram > 0 "
             "(4-5 = bullish, 0-1 = bearish).")
    rows = []
    for tf, a in ds.aux.items():
        s = E.timeframe_state(a, tf)
        rows.append({"Timeframe": s["tf"], "As of": str(s["date"].date()) if s["tf"].endswith(("Day", "Week")) else str(s["date"]),
                     "Trend": f"{s['trend']} ({s['score']}/5)", "Close": s["close"],
                     "EMA fast": s["ema_f"], "EMA mid": s["ema_m"], "EMA slow": s["ema_s"], "SMA mid": s["sma_m"],
                     "RSI": s["rsi"], "Support": s["support"], "Resistance": s["resistance"],
                     "Candles (last 3 bars)": "; ".join(f"{k}: {', '.join(x)}" for k, x in s["patterns"].items()) or "-"})
    st.dataframe(pd.DataFrame(rows).set_index("Timeframe").style.format(
        {c: "{:,.1f}" for c in ["Close", "EMA fast", "EMA mid", "EMA slow", "SMA mid", "Support", "Resistance"]} | {"RSI": "{:.0f}"},
        na_rep="-"), width="stretch")
    ups = sum(E.timeframe_state(a, t)["trend"] == "Bullish" for t, a in ds.aux.items())
    st.write(f"**Alignment:** {ups} of {len(ds.aux)} timeframes bullish.")

# --------------------------------------------------------------------------- chart
with tab_ch:
    tfsel = st.radio("Timeframe", ["1D", "1W"], horizontal=True)
    bars = daily if tfsel == "1D" else E.to_weekly(daily)
    aux = ds.aux["d" if tfsel == "1D" else "w"].reindex(bars.index)
    n_show = st.slider("Bars to show", 40, len(bars), min(len(bars), 160))
    bars, aux = bars.iloc[-n_show:], aux.iloc[-n_show:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=bars.index, open=bars.open, high=bars.high, low=bars.low, close=bars.close, name="Price"), 1, 1)
    for col, nm in [("ema_f", "EMA fast"), ("ema_m", "EMA mid"), ("ema_s", "EMA slow")]:
        fig.add_trace(go.Scatter(x=aux.index, y=aux[col], name=nm, line=dict(width=1.2)), 1, 1)
    fig.add_trace(go.Scatter(x=aux.index, y=aux.sma_m, name="SMA mid", line=dict(width=1.2, dash="dot")), 1, 1)
    bull = aux[[("cp_" + p) for p in E.BULLISH]].sum(axis=1) > 0
    bear = aux[[("cp_" + p) for p in E.BEARISH]].sum(axis=1) > 0
    fig.add_trace(go.Scatter(x=bars.index[bull], y=bars.low[bull] * 0.995, mode="markers", name="Bullish pattern",
                             marker=dict(symbol="triangle-up", size=9, color="green")), 1, 1)
    fig.add_trace(go.Scatter(x=bars.index[bear], y=bars.high[bear] * 1.005, mode="markers", name="Bearish pattern",
                             marker=dict(symbol="triangle-down", size=9, color="red")), 1, 1)
    last = aux.iloc[-1]
    for px, lab, col in [(last.sup_px, "support", "green"), (last.res_px, "resistance", "red")]:
        if pd.notna(px):
            fig.add_hline(y=px, line_dash="dash", line_color=col, annotation_text=f"{lab} {px:,.1f}", row=1, col=1)
    if tfsel == "1D":
        fig.add_hline(y=plan["tp"], line_color="green", line_width=1, annotation_text="target", row=1, col=1)
        fig.add_hline(y=plan["sl"], line_color="red", line_width=1, annotation_text="stop", row=1, col=1)
    fig.add_trace(go.Scatter(x=aux.index, y=aux.rsi, name="RSI", line=dict(width=1)), 2, 1)
    fig.add_hline(y=70, line_dash="dot", row=2, col=1); fig.add_hline(y=30, line_dash="dot", row=2, col=1)
    fig.update_layout(height=720, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Triangles mark bars where at least one bullish / bearish candlestick pattern fired. Dashed lines = nearest swing-based support / resistance now.")

# --------------------------------------------------------------------------- models
with tab_m:
    st.write("Honest scores: for every fold the model is trained **only on the past** (with a gap of one holding period so no label overlaps "
             "the test data) and scored on the next unseen block.")
    t = res.table.copy()
    st.dataframe(t.style.format({"AUC": "{:.3f}", "AUC ±SE": "{:.3f}", "Log-loss": "{:.3f}", "Brier": "{:.3f}", "Win rate": "{:.1%}",
                                 "Avg net return/trade": "{:.2%}", "Profit factor": "{:.2f}"}, na_rep="-")
                 .highlight_max(subset=["AUC"], color="#1f6f3f"), width="stretch")
    b = v["baseline"]
    st.write(f"**Best model: {res.best}.**  Baseline (take every signal in the same test zone): {b['n']} trades, win {b['win_rate']:.1%}, "
             f"avg {b['avg']:.2%} per trade.")
    if res.null_test:
        n_ = res.null_test
        st.write(f"**Significance check** ({n_['model']}): real AUC {n_['real_auc']:.3f} vs {n_['null_mean']:.3f} ± {n_['null_sd']:.3f} when the labels are "
                 f"circularly shifted ({n_['n_perm']} runs, best null {n_['null_max']:.3f}) -> **p = {n_['p_value']:.3f}**.")
    ca, cb = st.columns(2)
    with ca:
        f1 = go.Figure(go.Bar(x=[m.split(" (")[0] for m in t.index], y=t["AUC"], error_y=dict(array=t["AUC ±SE"])))
        f1.add_hline(y=0.5, line_dash="dash"); f1.update_layout(title="Out-of-fold AUC (0.5 = coin flip)", height=330, margin=dict(t=40))
        st.plotly_chart(f1, width="stretch")
    with cb:
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=res.nn_loss, name="final fit (all data)"))
        for i, l in enumerate(res.nn_fold_loss[:5]):
            f2.add_trace(go.Scatter(x=np.arange(len(l)), y=l, name=f"fold {i + 1}", line=dict(width=1), opacity=.6))
        f2.update_layout(title=f"Neural net training loss, {len(res.nn_loss):,} epochs of gradient descent", height=330,
                         xaxis_title="epoch", yaxis_title="loss", margin=dict(t=40))
        st.plotly_chart(f2, width="stretch")
    mdl = st.selectbox("Out-of-fold P(win) vs what actually happened", list(res.oof), index=list(res.oof).index(res.best))
    o = res.oof[mdl].dropna()
    f3 = go.Figure()
    f3.add_trace(go.Scatter(x=o.index, y=o, name="P(win)", line=dict(width=1.5)))
    won = res.y[res.X.index.get_indexer(o.index)] == 1
    f3.add_trace(go.Scatter(x=o.index[won], y=[1.04] * won.sum(), mode="markers", name="trade won", marker=dict(color="green", size=5)))
    f3.add_trace(go.Scatter(x=o.index[~won], y=[-0.04] * (~won).sum(), mode="markers", name="trade lost", marker=dict(color="red", size=5)))
    f3.add_hline(y=cfg.threshold, line_dash="dash", annotation_text="threshold")
    f3.update_layout(height=320, margin=dict(t=20), yaxis_range=[-0.1, 1.1])
    st.plotly_chart(f3, width="stretch")
    with st.expander("Hypothesis tests - is it real or luck?", expanded=False):
        INF.render_streamlit(st, res.tests, cfg)
    st.write("In-sample (training-data) fit of the final models - compare with the table above to see over-fitting:")
    st.dataframe(pd.DataFrame(res.train_stats).T.rename(columns={"in_sample_auc": "In-sample AUC", "in_sample_acc": "In-sample accuracy"})
                 .style.format("{:.3f}"), width="stretch")

# --------------------------------------------------------------------------- drivers
with tab_f:
    st.write("Share of tree-model importance (Random Forest + Gradient Boosting) by the parameters you asked about:")
    g = res.group_importance
    st.plotly_chart(go.Figure(go.Bar(x=g.values, y=g.index, orientation="h")).update_layout(height=280, margin=dict(t=10)),
                    width="stretch")
    top = res.importance.head(20)
    st.plotly_chart(go.Figure(go.Bar(x=top.values[::-1], y=top.index[::-1], orientation="h")).update_layout(
        height=520, title="Top 20 features (prefix d_=daily, w_=weekly, h1_=1H, m30_=30m)", margin=dict(t=40)), width="stretch")
    pc = [c for c in res.X.columns if "_cp_" in c]
    if pc:
        st.write("Candlestick pattern occurrences in the training sample, and how often a trade entered the next day won:")
        rows = []
        for c in pc:
            m_ = res.X[c] == 1
            if m_.sum():
                rows.append({"Pattern": c, "Times seen": int(m_.sum()), "Win rate after": float(res.y[m_.values].mean()),
                             "Avg net return": float(res.ret[m_.values].mean())})
        st.dataframe(pd.DataFrame(rows).sort_values("Times seen", ascending=False).set_index("Pattern")
                     .style.format({"Win rate after": "{:.0%}", "Avg net return": "{:.2%}"}), width="stretch")
        st.caption("Single patterns appear a handful of times, so these rates are anecdotes, not evidence.")

# --------------------------------------------------------------------------- final holdout
with tab_hld:
    h = res.holdout_summary
    st.write(f"Untouched chronological test window: **{h['start']} to {h['end']}** ({h['samples']} matured trade labels). "
             "The best model was selected using development-period walk-forward results only.")
    st.dataframe(h["model_table"].style.format({"AUC":"{:.3f}","Log-loss":"{:.3f}","Brier":"{:.3f}"}),width="stretch")
    a,b,c=st.columns(3)
    a.metric("Best-model holdout AUC",f"{h['best_auc']:.3f}")
    b.metric("Ensemble Brier score",f"{h['ensemble_brier']:.3f}")
    c.metric("Ensemble log-loss",f"{h['ensemble_log_loss']:.3f}")
    hs,bs=h["take_stats"],h["baseline"]
    st.write(f"**Matched decision rule:** best-model P(win) >= {h['threshold']:.0%} AND ensemble mean >= {h['threshold']:.0%}.")
    st.write(f"TAKE: {hs['n']} trades, win rate {hs['win_rate']:.1%}, average net return {hs['avg']:.2%}.")
    st.write(f"Baseline (every holdout entry): {bs['n']} trades, win rate {bs['win_rate']:.1%}, average net return {bs['avg']:.2%}.")
    st.warning("This is one historical holdout, not proof of future performance. Trade labels overlap, so the effective number of independent episodes is smaller than the row count.")

# --------------------------------------------------------------------------- method
with tab_h:
    st.markdown(f"""
**Validation design.** Development walk-forward folds use chronological Platt calibration. A separate final holdout is not used for model selection or calibration. A full holding-period gap prevents development labels from resolving inside holdout bars. Live models are refit on all matured labels only after holdout scores are computed.

**Label.** A signal at the close of day *t* enters at the *next open*.  The trade wins if the net return is positive:
target {cfg.tp:.0%} / stop {cfg.sl:.0%} (stop assumed first if both are touched in one candle; gaps fill at the open), otherwise exit at the close of
day {cfg.horizon}.  Round-trip cost {cfg.cost:.2%} is deducted.

**Features** (all computed with data available at the close of *t*; checked by a truncation test): 20 candlestick patterns (doji, dragonfly/gravestone,
spinning top, hammer, hanging man, inverted hammer, shooting star, marubozu, engulfing, harami, piercing line, dark-cloud cover, morning/evening star,
three soldiers/crows) + candle anatomy; SMA/EMA distances, spreads, stacks and slopes; swing-pivot support/resistance (confirmed *k* bars late),
rolling highs/lows and classic pivot points; RSI, MACD, ATR, returns and volume.  Weekly bars are resampled from daily and only the last *completed* week is used.

**Models.** Neural net written in NumPy (tanh-tanh-sigmoid, hand-derived back-propagation verified against numerical gradients, full-batch gradient descent
with momentum, L2), Gradient Boosting, Random Forest, Extra Trees, Logistic Regression.

**Caveats you should keep in mind**
- Consecutive days share the same future, so labels are heavily autocorrelated.  {len(res.y)} samples behave like roughly {max(1, len(res.y) // cfg.horizon)} independent trades.
  The ± on AUC ignores this and is too optimistic - the circular-shift p-value is the fairer check.
- One year of one stock is one market regime.  Edge found here may vanish in a different regime.
- Do not repeatedly tune against the final holdout. Repeated inspection turns it into another validation set.
- Company profits / fundamentals are not in an OHLC export and are not used.
- Intraday timeframes only help if you supply 1H / 30m files covering the same dates; otherwise they are skipped.
- This is a research aid for paper trading, not advice.
""")
