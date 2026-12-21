"""Pooled multi-stock training + Monte Carlo.  Appears automatically in the Streamlit sidebar."""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import engine as E
import inference as INF

st.set_page_config(page_title="Multi-stock + Monte Carlo", layout="wide")
st.title("Multi-stock pooled model + Monte Carlo")
st.caption("One model learns from many stocks at once, is validated walk-forward by calendar date, then gives a TAKE/SKIP per stock. "
           "Monte Carlo then stress-tests the out-of-sample trades. Research aid, not advice.")

with st.sidebar:
    st.header("1. Data")
    files = st.file_uploader("Daily CSVs, one per stock (10+ stocks, 3+ years each is the goal)", type="csv", accept_multiple_files=True)
    demo = st.selectbox("...or a built-in test universe (SYNTHETIC, not real prices)",
                        ["none", "random walks (no edge - negative control)", "planted trends (edge exists - positive control)"])
    st.header("2. Trade rules")
    c1, c2 = st.columns(2)
    tp = c1.number_input("Target %", 1.0, 50.0, 10.0, 0.5) / 100
    sl = c2.number_input("Stop %", 1.0, 50.0, 10.0, 0.5) / 100
    horizon = st.slider("Max holding days", 10, 60, 30)
    cost = st.number_input("Round-trip cost %", 0.0, 2.0, 0.20, 0.05) / 100
    thr = st.slider("Take if P(win) >=", 0.40, 0.80, 0.55, 0.01)
    epochs = st.select_slider("NN epochs", [500, 1500, 5000, 10000], value=1500,
                              help="Pooled data is much larger, so 10,000 epochs takes several minutes.")
    perms = st.select_slider("Significance shifts", [0, 15, 30], value=15)
    st.header("3. Monte Carlo")
    max_pos = st.slider("Max simultaneous positions", 1, 15, 5)
    alloc = st.slider("Capital per trade %", 1, 25, 10) / 100
    block = st.slider("Bootstrap block (trades)", 1, 10, 3, help="Keeps losing streaks / clustering realistic.")
    sims = st.select_slider("Simulations", [1000, 5000, 10000], value=5000)
    ruin = st.slider("'Ruin' drawdown %", 10, 60, 30) / 100
    run = st.button("Train & simulate", type="primary", width="stretch")


def sym(name):
    m = re.search(r"Equity-(.+?)-EQ", name)
    return (m.group(1) if m else os.path.splitext(name)[0])[:14]


if run:
    try:
        stocks = {}
        if demo != "none":
            stocks = E.make_synthetic_universe(8, 3.0, seed=7, regimes=demo.startswith("planted"))
            st.warning("Using SYNTHETIC prices - this is a test of the machinery, not of any real stock.")
        for f in files or []:
            df, notes = E.load_ohlcv(f)
            for n in notes:
                st.warning(f"{f.name}: {n}")
            stocks[sym(f.name)] = df
        if not stocks:
            st.error("Upload at least one CSV or pick a test universe."); st.stop()
        cfg = E.Config(tp=tp, sl=sl, horizon=horizon, cost=cost, threshold=thr, epochs=epochs, null_perms=perms)
        bar = st.progress(0.0, text="Starting...")
        res = E.run_multi(stocks, cfg, progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
        bar.empty()
        calendar = np.unique(np.concatenate([df.index.values for df in stocks.values()]))
        capped = E.capacity_filter(res.trades, max_pos, trading_dates=calendar)
        mc = E.monte_carlo(capped.ret.values, alloc=alloc, n_sims=sims, block=block, ruin_dd=ruin) if len(capped) >= 8 else None
        st.session_state["multi"] = (res, capped, mc, alloc, max_pos)
    except Exception as ex:
        st.error(str(ex)); st.stop()

if "multi" not in st.session_state:
    st.info("Upload several daily CSVs (or pick a test universe) and press **Train & simulate**.")
    st.stop()
res, capped, mc, alloc, max_pos = st.session_state["multi"]
cfg = res.cfg
t_sig, t_mod, t_hold, t_mc, t_drv, t_help = st.tabs(["Signals per stock", "Pooled models", "Final holdout", "Monte Carlo", "What drives it", "Read this"])

with t_sig:
    for n in res.notes:
        st.caption("note: " + n)
    st.dataframe(res.signals.style.format({"Last close": "{:,.2f}", res.signals.columns[2]: "{:.1%}", "Ensemble mean": "{:.1%}"}), width="stretch")
    st.write("P(win) by model:")
    st.dataframe(res.live.style.format("{:.1%}"), width="stretch")
    if len(res.stock_table):
        st.write("How the best model did on each stock, out-of-sample (small samples per stock - treat as colour only):")
        st.dataframe(res.stock_table.style.format({"AUC": "{:.2f}", "Win rate": "{:.0%}", "Avg net return/trade": "{:.2%}"}, na_rep="-"), width="stretch")

with t_mod:
    t = res.table
    st.dataframe(t.style.format({"AUC": "{:.3f}", "AUC ±SE": "{:.3f}", "Log-loss": "{:.3f}", "Brier": "{:.3f}", "Win rate": "{:.1%}",
                                 "Avg net return/trade": "{:.2%}", "Profit factor": "{:.2f}"}, na_rep="-"), width="stretch")
    b = res.baseline
    st.write(f"**Best: {res.best}.** Taking every signal in the same out-of-sample period: {b['n']:,} trades, win {b['win_rate']:.1%}, "
             f"avg {b['avg']:.2%} per trade.")
    if res.null_test:
        n_ = res.null_test
        st.write(f"**Significance** ({n_['model']}): real AUC {n_['real_auc']:.3f} vs {n_['null_mean']:.3f} ± {n_['null_sd']:.3f} when each stock's labels are "
                 f"shifted in time ({n_['n_perm']} runs) -> **p = {n_['p_value']:.3f}**.")
    with st.expander("Hypothesis tests - is it real or luck?", expanded=False):
        INF.render_streamlit(st, res.tests, cfg)
    if len(res.nn_loss):
        st.plotly_chart(go.Figure(go.Scatter(y=res.nn_loss)).update_layout(title="Neural-net loss (final fit)", height=300, margin=dict(t=40),
                                                                           xaxis_title="epoch"), width="stretch")

with t_hold:
    h = res.holdout_summary
    st.write(f"Chronological holdout: **{h['start']} to {h['end']}**, with a full holding-period purge gap before it.")
    st.dataframe(h["model_table"].style.format({"AUC":"{:.3f}","Log-loss":"{:.3f}","Brier":"{:.3f}"}),width="stretch")
    a,b,c=st.columns(3)
    a.metric("Selected model holdout AUC",f"{h['best_auc']:.3f}")
    b.metric("Ensemble Brier",f"{h['ensemble_brier']:.3f}")
    c.metric("Ensemble log-loss",f"{h['ensemble_log_loss']:.3f}")
    ss,baseline=h["take_stats"],h["baseline"]
    st.write(f"Matched best-model + ensemble threshold rule: TAKE {ss['n']} trades, win rate {ss['win_rate']:.1%}, mean net return {ss['avg']:.2%}.")
    st.write(f"Take-every-entry baseline: {baseline['n']} trades, win rate {baseline['win_rate']:.1%}, mean net return {baseline['avg']:.2%}.")
    st.warning("One holdout is evidence, not proof. Cross-stock correlations and overlapping labels reduce the effective sample size.")

with t_mc:
    if mc is None:
        st.warning(f"Only {len(capped)} trades survive the {max_pos}-position limit - need at least 8 for a Monte Carlo. "
                   "Add more stocks or history, lower the threshold, or raise the position limit.")
    else:
        i = mc["input"]
        st.write(f"Input: **{mc['n_input']} out-of-sample trades** (from {len(res.trades):,} raw signals, after allowing at most {max_pos} open positions at once). "
                 f"Win rate {i['win_rate']:.0%}, average {i['avg']:.2%} per trade net of costs. Each trade uses {alloc:.0%} of equity. "
                 f"{mc['n_sims']:,} block-bootstrap paths.")
        a, b_, c, d = st.columns(4)
        a.metric("Median final return", f"{mc['final'][50]:+.1%}")
        b_.metric("5th - 95th pct", f"{mc['final'][5]:+.0%} / {mc['final'][95]:+.0%}")
        c.metric("Chance of ending in loss", f"{mc['p_loss']:.0%}")
        d.metric(f"Chance of {mc['ruin_dd']:.0%}+ drawdown", f"{mc['p_ruin']:.0%}")
        e1, e2 = st.columns(2)
        e1.metric("Median max drawdown", f"{mc['maxdd'][50]:.1%}", f"95th pct {mc['maxdd'][95]:.1%}", delta_color="off")
        e2.metric("Longest losing streak (median)", f"{mc['streak'][50]:.0f} trades", f"95th pct {mc['streak'][95]:.0f}", delta_color="off")
        x = np.arange(mc["fan"][50].size)
        f = go.Figure()
        f.add_trace(go.Scatter(x=x, y=mc["fan"][95], line=dict(width=0), showlegend=False))
        f.add_trace(go.Scatter(x=x, y=mc["fan"][5], fill="tonexty", line=dict(width=0), name="5-95%", fillcolor="rgba(100,150,250,0.2)"))
        f.add_trace(go.Scatter(x=x, y=mc["fan"][75], line=dict(width=0), showlegend=False))
        f.add_trace(go.Scatter(x=x, y=mc["fan"][25], fill="tonexty", line=dict(width=0), name="25-75%", fillcolor="rgba(100,150,250,0.4)"))
        f.add_trace(go.Scatter(x=x, y=mc["fan"][50], name="median", line=dict(color="royalblue")))
        f.add_hline(y=1.0, line_dash="dash")
        f.update_layout(title="Equity paths (1.0 = start)", xaxis_title="trade #", height=380, margin=dict(t=40))
        st.plotly_chart(f, width="stretch")
        h = go.Figure(go.Histogram(x=mc["max_dd_all"], nbinsx=40))
        h.add_vline(x=mc["ruin_dd"], line_dash="dash", annotation_text="ruin line")
        h.update_layout(title="Distribution of worst drawdown", height=300, margin=dict(t=40))
        st.plotly_chart(h, width="stretch")
        st.caption("Monte Carlo only re-arranges the trades it is given. If those trades came from a model with no real edge, "
                   "it will say so (negative control: median loss, ~95% chance of losing). It cannot manufacture evidence.")

with t_drv:
    g = res.group_importance
    st.plotly_chart(go.Figure(go.Bar(x=g.values, y=g.index, orientation="h")).update_layout(height=280, margin=dict(t=10)), width="stretch")
    top = res.importance.head(20)
    st.plotly_chart(go.Figure(go.Bar(x=top.values[::-1], y=top.index[::-1], orientation="h")).update_layout(height=520, margin=dict(t=10)), width="stretch")

with t_help:
    st.markdown("""
**How to read it.** (1) *Pooled models*: is AUC clearly above ~0.55 and the significance p-value small? If not, the signals are noise - ignore them.
(2) *Signals per stock*: only meaningful if (1) holds. (3) *Monte Carlo*: shows how bumpy the ride would be *if* the edge is real.

**Controls.** The built-in synthetic universes exist to check the machinery: on random walks the app should say "no edge, SKIP" (it does),
and on planted trends it should find one (it does). Real markets sit somewhere in between and are much noisier.

**Limits.** Stocks that move together are not independent. Costs here are a flat %, with no slippage model. Past walk-forward results do not guarantee future ones.
""")
