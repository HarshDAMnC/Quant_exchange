"""Strategy 3 - probability & pricing theory (lognormal, z-values, Markov chain, barrier probabilities, replication)."""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats as sps

import engine as E
import quant as Q

st.set_page_config(page_title="Strategy 3 - probability theory", layout="wide")
st.title("Strategy 3 - probability & pricing theory")
st.caption("Lognormal prices + z-values, distribution tests, Markov chain, barrier probabilities and replicating portfolios -> "
           "a take/skip rule, back-tested with no look-ahead. Research aid, not advice.")

with st.sidebar:
    st.header("1. Data")
    files = st.file_uploader("Daily CSVs (one per stock)", type="csv", accept_multiple_files=True)
    demo = st.selectbox("...or SYNTHETIC test universe (not real prices)",
                        ["none", "random walks (no edge)", "planted trends (edge exists)"])
    st.header("2. Trade rules")
    direction = st.radio("Direction", ["long", "short"], horizontal=True)
    c1, c2 = st.columns(2)
    tp = c1.number_input("Target %", 1.0, 50.0, 10.0, 0.5) / 100
    sl = c2.number_input("Stop %", 1.0, 50.0, 10.0, 0.5) / 100
    horizon = st.slider("Max holding days", 10, 60, 30)
    cost = st.number_input("Round-trip cost %", 0.0, 2.0, 0.20, 0.05) / 100
    st.header("3. Strategy knobs")
    window = st.slider("Volatility / Markov window (days)", 60, 250, 120)
    dwin = st.slider("Drift window (days)", 20, 120, 60)
    gate = st.slider("Use drift only if |t| >=", 0.0, 3.0, 2.0, 0.5, help="0 = always trust the sample mean. 2 = ~95% significance.")
    k = st.radio("Markov states", [3, 5], horizontal=True)
    max_z = st.slider("Skip if target z-value >", 0.5, 3.0, 1.5, 0.1)
    mode = st.radio("An engine votes YES when...", ["P(target) >= threshold", "excess expected return > 0"])
    pmin = st.slider("P(target hit first) threshold", 0.20, 0.60, 0.35, 0.01, disabled=mode.startswith("excess"))
    use_hist = st.checkbox("Include 'historical frequency' engine in the vote", True)
    paths = st.select_slider("Simulated paths", [500, 1500, 3000], value=1500)
    rf = st.number_input("Risk-free rate % (for the claims tab)", 0.0, 15.0, 6.5, 0.25) / 100
    st.header("4. Monte Carlo on taken trades")
    max_pos = st.slider("Max simultaneous positions", 1, 15, 5)
    alloc = st.slider("Capital per trade %", 1, 25, 10) / 100
    run = st.button("Run strategy", type="primary", width="stretch")


def sym(name):
    m = re.search(r"Equity-(.+?)-EQ", name)
    return (m.group(1) if m else os.path.splitext(name)[0])[:14]


if run:
    try:
        stocks = {}
        if demo != "none":
            stocks = E.make_synthetic_universe(6, 3.0, seed=7, regimes=demo.startswith("planted"))
            st.warning("SYNTHETIC prices - this tests the machinery, not any real stock.")
        for f in files or []:
            df, notes = E.load_ohlcv(f)
            for n in notes:
                st.warning(f"{f.name}: {n}")
            stocks[sym(f.name)] = df
        if not stocks:
            st.error("Upload at least one CSV or pick a test universe."); st.stop()
        cfg = Q.QConfig(direction=direction, tp=tp, sl=sl, horizon=horizon, cost=cost, window=window, drift_window=min(dwin, window),
                        t_gate=gate, markov_k=k, n_paths=paths, max_z=max_z, use_hist=use_hist,
                        vote_mode="p_target" if mode.startswith("P(") else "excess_ev", min_p_target=pmin)
        bank = Q.DrawBank(cfg.n_paths, cfg.horizon, cfg.seed)
        bar = st.progress(0.0, text="Back-testing...")
        bts = {}
        for i, (name, df) in enumerate(stocks.items()):
            if len(df) < cfg.window + cfg.horizon + 40:
                st.warning(f"{name}: too short for window {cfg.window} - skipped."); continue
            bts[name] = Q.rolling_backtest(df, cfg, bank, progress=lambda f, m, i=i, name=name:
                                           bar.progress(min((i + f) / len(stocks), 1.0), text=f"{name}: {m}"))
        bar.empty()
        if not bts:
            st.error("No stock had enough history."); st.stop()
        ev = Q.evaluate(bts, cfg, n_perm=100)
        calendar = np.unique(np.concatenate([df.index.values for df in stocks.values() if df.index.size]))
        trades = E.capacity_filter(Q.to_trades(ev), max_pos, trading_dates=calendar) if len(ev["trades"]) else pd.DataFrame()
        mc = E.monte_carlo(trades.ret.values, alloc=alloc, n_sims=5000, block=3) if len(trades) >= 8 else None
        st.session_state["q"] = dict(stocks={k_: stocks[k_] for k_ in bts}, bts=bts, ev=ev, cfg=cfg, bank=bank, mc=mc,
                                     trades=trades, rf=rf, max_pos=max_pos, alloc=alloc)
    except Exception as ex:
        st.error(str(ex)); st.stop()

if "q" not in st.session_state:
    st.info("Upload daily CSVs (or pick a synthetic universe) and press **Run strategy**.")
    st.stop()
S = st.session_state["q"]
stocks, bts, ev, cfg, bank, mc, trades, rf = S["stocks"], S["bts"], S["ev"], S["cfg"], S["bank"], S["mc"], S["trades"], S["rf"]
name = st.selectbox("Stock to analyse", list(stocks))
df = stocks[name]
lr = np.log(df.close).diff().dropna().values
r_win = lr[-cfg.window:]
an = Q.analyze(r_win, cfg, bank)
rs = an["stats"]
last_close = float(df.close.iloc[-1])
sg = "+" if cfg.direction == "long" else "-"
tp_px = last_close * (1 + cfg.tp) if cfg.direction == "long" else last_close * (1 - cfg.tp)
sl_px = last_close * (1 - cfg.sl) if cfg.direction == "long" else last_close * (1 + cfg.sl)

tabs = st.tabs(["Verdict", "Distribution & z-values", "Barrier probabilities", "Markov chain", "Claims & replication", "Back-test + Monte Carlo", "Read this"])

# ------------------------------------------------------------------ verdict
with tabs[0]:
    rows = []
    for n_, b in bts.items():
        x = b.iloc[-1]
        rows.append({"Stock": n_, "As of": str(b.index[-1].date()), "Signal": x.action, "Votes": int(x.votes),
                     "P(target) lognormal": x.p_tp_ln, "P(target) Markov": x.p_tp_mk, "P(target) historical": x.p_hist,
                     "Excess EV lognormal": x.ev_lognormal, "Excess EV Markov": x.ev_markov,
                     "Target z": x.z_req, "Drift t-stat": x.drift_t})
    T = pd.DataFrame(rows).set_index("Stock")
    st.dataframe(T.style.format({"P(target) lognormal": "{:.1%}", "P(target) Markov": "{:.1%}", "P(target) historical": "{:.1%}",
                                 "Excess EV lognormal": "{:+.2%}", "Excess EV Markov": "{:+.2%}",
                                 "Target z": "{:.2f}", "Drift t-stat": "{:+.2f}"}, na_rep="-"), width="stretch")
    x = bts[name].iloc[-1]
    d = Q.decide(Q.engine_values(x, cfg), x.z_req, cfg, x.drift_t)
    col = {"TAKE": "green", "SKIP": "red"}.get(d["action"], "orange")
    st.markdown(f"### {name}: :{col}[{d['action']}]")
    st.write(f"{d['reason']}.  Entry ~ {last_close:,.2f}, target {tp_px:,.2f}, stop {sl_px:,.2f}, max {cfg.horizon} days.")
    st.write(f"The target is **{x.z_req:.2f}** standard deviations away over {cfg.horizon} days "
             f"(a z of {cfg.max_z:.1f}+ means the move is rarely reached in time).  Drift t-stat over the last {cfg.drift_window} days: **{x.drift_t:+.2f}** "
             f"({'significant' if abs(x.drift_t) >= 2 else 'not significant'} at ~95%).")
    st.caption(("Rule: TAKE needs >= %d engines with P(target hit first) >= %.0f%% and a reachable target (z <= %.1f)." % (cfg.min_votes, 100 * cfg.min_p_target, cfg.max_z))
               if cfg.vote_mode == "p_target" else
               ("Rule: TAKE needs >= %d engines with positive excess return over the zero-drift benchmark and a reachable target." % cfg.min_votes))

# ------------------------------------------------------------------ distribution
with tabs[1]:
    a, b_, c, d_ = st.columns(4)
    a.metric("Historical annual volatility", f"{rs['sigma_ann']:.1%}")
    b_.metric("Annual drift (arith.)", f"{(rs['m'] * 252 + rs['sigma_ann'] ** 2 / 2):+.1%}")
    c.metric("Drift t-stat (drift window)", f"{rs['drift_t']:+.2f}")
    d_.metric("GARCH forecast daily vol", f"{an['s_garch']:.2%}", f"{an['garch']['method']}")
    st.write(f"**Reading it.** Skew {rs['skew']:+.2f}, excess kurtosis {rs['excess_kurtosis']:+.2f}, Jarque-Bera p = {rs['jb_p']:.3f} "
             f"({'returns look non-normal (fat tails): a lognormal model understates extreme moves' if rs['jb_p'] < 0.05 else 'no strong evidence against normality in this window'}). "
             f"With the standard error above, a 'drift' of a few % per year is indistinguishable from zero - that is why the strategy only uses drift when |t| passes the gate.")
    h = go.Figure(go.Histogram(x=r_win, histnorm="probability density", nbinsx=40, name="daily log returns"))
    xs = np.linspace(r_win.min(), r_win.max(), 200)
    h.add_trace(go.Scatter(x=xs, y=sps.norm.pdf(xs, r_win.mean(), r_win.std()), name="fitted normal"))
    h.update_layout(title="Daily log returns vs normal (-> lognormal prices)", height=320, margin=dict(t=40))
    st.plotly_chart(h, width="stretch")

    st.subheader("Probability that the stock closes at a price")
    m_used, s_ = an["m_used"], an["s"]
    e1, e2, e3 = st.columns(3)
    K = e1.number_input("Price K", value=float(round(tp_px, 2)), step=1.0)
    T_days = e2.slider("Days ahead", 1, 90, cfg.horizon)
    K2 = e3.number_input("Upper price (for 'between')", value=float(round(last_close * 1.05, 2)), step=1.0)
    pa = Q.prob_close_above(last_close, K, T_days, m_used, s_)
    st.write(f"z = (ln(K/S0) - m*T)/(s*sqrt(T)) = **{pa['z']:.3f}**  ->  P(close above {K:,.1f}) = **{pa['p_above']:.1%}**, "
             f"P(close below) = {pa['p_below']:.1%}, P(close between {min(K, K2):,.1f} and {max(K, K2):,.1f}) = "
             f"{Q.prob_close_between(last_close, min(K, K2), max(K, K2), T_days, m_used, s_):.1%}")
    emp_T = np.log(df.close).diff(T_days).dropna().values
    if len(emp_T) > 30:
        thr_ = np.log(K / last_close)
        st.caption(f"Check against history: in this file, {T_days}-day log-moves were >= ln(K/S0) in {(emp_T >= thr_).mean():.1%} of all windows "
                   f"(unconditional, with the file's own drift).")
    days = np.arange(1, 61)
    qs = {q: [Q.lognormal_quantiles(last_close, t, m_used, s_, (q,))[q] for t in days] for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    f = go.Figure()
    f.add_trace(go.Scatter(x=days, y=qs[0.95], line=dict(width=0), showlegend=False))
    f.add_trace(go.Scatter(x=days, y=qs[0.05], fill="tonexty", line=dict(width=0), name="5-95%", fillcolor="rgba(100,150,250,0.2)"))
    f.add_trace(go.Scatter(x=days, y=qs[0.75], line=dict(width=0), showlegend=False))
    f.add_trace(go.Scatter(x=days, y=qs[0.25], fill="tonexty", line=dict(width=0), name="25-75%", fillcolor="rgba(100,150,250,0.4)"))
    f.add_trace(go.Scatter(x=days, y=qs[0.5], name="median", line=dict(color="royalblue")))
    f.add_hline(y=tp_px, line_dash="dash", line_color="green", annotation_text="target")
    f.add_hline(y=sl_px, line_dash="dash", line_color="red", annotation_text="stop")
    f.update_layout(title="Lognormal price cone", xaxis_title="days ahead", height=340, margin=dict(t=40))
    st.plotly_chart(f, width="stretch")
    zt = (r_win[-1] - r_win.mean()) / r_win.std()
    z20 = (df.close.iloc[-1] - df.close.iloc[-20:].mean()) / df.close.iloc[-20:].std()
    st.caption(f"Z-values today: last daily return {zt:+.2f} std-devs from its mean; price is {z20:+.2f} std-devs from its 20-day average.")

# ------------------------------------------------------------------ barrier
with tabs[2]:
    st.write(f"Probability that a {cfg.direction} trade hits its **{cfg.tp:.0%} target before the {cfg.sl:.0%} stop** within {cfg.horizon} days, from three engines "
             f"(net of {cfg.cost:.2%} cost). 'Excess' = what the drift view adds over the zero-drift benchmark.")
    lab = E.triple_barrier(df, E.Config(direction=cfg.direction, tp=cfg.tp, sl=cfg.sl, horizon=cfg.horizon, cost=cfg.cost)).dropna(subset=["ret"])
    up_l = np.log(1 + cfg.tp) if cfg.direction == "long" else np.log(1 + cfg.sl)
    dn_l = -np.log(1 - cfg.sl) if cfg.direction == "long" else -np.log(1 - cfg.tp)
    pcf = Q.barrier_closed_form(up_l, dn_l, an["m_used"], an["s"])
    pcf = pcf if cfg.direction == "long" else 1 - pcf
    rows = [{"Engine": "Lognormal (GBM) simulation", "P(target)": an["gbm"]["p_tp"], "P(stop)": an["gbm"]["p_sl"], "P(time-out)": an["gbm"]["p_to"], "EV": an["gbm"]["ev"], "Zero-drift EV": an["gbm0"]["ev"]},
            {"Engine": f"Markov chain ({cfg.markov_k} states) bootstrap", "P(target)": an["markov"]["p_tp"], "P(stop)": an["markov"]["p_sl"], "P(time-out)": an["markov"]["p_to"], "EV": an["markov"]["ev"], "Zero-drift EV": an["markov0"]["ev"]},
            {"Engine": "Historical frequency (this file, all entries)", "P(target)": (lab.outcome == 1).mean(), "P(stop)": (lab.outcome == -1).mean(), "P(time-out)": (lab.outcome == 0).mean(), "EV": lab.ret.mean(), "Zero-drift EV": np.nan}]
    BT = pd.DataFrame(rows).set_index("Engine")
    st.dataframe(BT.style.format("{:.1%}", na_rep="-").format({"EV": "{:+.2%}", "Zero-drift EV": "{:+.2%}"}, na_rep="-"), width="stretch")
    st.write(f"Closed-form (infinite horizon, continuous monitoring) P(target before stop) with the same drift: **{pcf:.1%}** "
             f"- the simulation is lower because it stops at {cfg.horizon} days. For zero log-drift this is b/(a+b) with a = ln(1{sg}target), b = ln-distance to the stop.")
    fig = go.Figure()
    for lbl, key, colr in [("target", "P(target)", "green"), ("stop", "P(stop)", "red"), ("time-out", "P(time-out)", "gray")]:
        fig.add_trace(go.Bar(x=BT.index, y=BT[key], name=lbl, marker_color=colr))
    fig.update_layout(barmode="stack", height=320, margin=dict(t=10), yaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ markov
with tabs[3]:
    mk = an["model"]; nm = Q.STATE_NAMES[mk.k]
    st.write(f"Daily returns are sorted into {mk.k} states ({', '.join(nm)}) using the last {cfg.window} days. The transition matrix shows P(tomorrow's state | today's state).")
    hm = go.Figure(go.Heatmap(z=mk.P, x=[f"to {x}" for x in nm], y=[f"from {x}" for x in nm], text=np.round(mk.P, 2), texttemplate="%{text}", colorscale="Blues"))
    hm.update_layout(height=340, margin=dict(t=10)); st.plotly_chart(hm, width="stretch")
    a, b_, c = st.columns(3)
    a.metric("Today's state", nm[mk.last_state])
    b_.metric("Memory test p-value (chi-square)", f"{mk.chi2_p:.3f}" if mk.chi2_p == mk.chi2_p else "n/a")
    c.metric("Stationary distribution", " / ".join(f"{p:.0%}" for p in mk.pi))
    st.write("**Reading it.** A small p-value (< 0.05) means today's state genuinely tells you something about tomorrow's; a large one means daily returns behave like independent draws "
             "and the chain adds nothing. " + ("Here: **evidence of memory**." if mk.chi2_p < 0.05 else "Here: **no evidence of memory**, as is typical for daily returns."))
    nstep = pd.DataFrame({f"{n} day(s)": Q.n_step(mk, mk.last_state, n) for n in (1, 2, 5, 10, 30)}, index=nm)
    st.write("Probability of being in each state after n days, starting from today's state (matrix power P^n):")
    st.dataframe(nstep.style.format("{:.1%}"), width="stretch")
    st.dataframe(pd.DataFrame(mk.counts.astype(int), index=[f"from {x}" for x in nm], columns=[f"to {x}" for x in nm]), width="stretch")

# ------------------------------------------------------------------ claims
with tabs[4]:
    sigma = rs["sigma_ann"]; Ty = cfg.horizon / 252
    mu = an["m_used"] * 252 + sigma ** 2 / 2
    st.write(f"A {cfg.direction} trade held to the horizon with a +{cfg.tp:.0%} cap and -{cfg.sl:.0%} floor pays "
             f"`clip(S_T - S0, -stop, +target)`. That payoff equals **stock + put(K = S0(1-stop)) - call(K = S0(1+target))**, a *collar*. "
             f"(This European version ignores early exit.) Inputs: S0 = {last_close:,.2f}, sigma = {sigma:.1%}, r = {rf:.2%}, T = {cfg.horizon} days, real-world drift mu = {mu:+.1%}.")
    cv = Q.collar_view(last_close, cfg.tp, cfg.sl, Ty, mu, sigma, rf)
    a, b_, c = st.columns(3)
    a.metric("Real-world expected payoff", f"{cv['E_real']:+.2%} of S0")
    b_.metric("Risk-neutral fair value (PV)", f"{cv['PV_fair']:+.2%} of S0")
    c.metric("Difference = your view on drift", f"{(cv['E_real'] - cv['E_rn_forward']):+.2%}")
    rn = Q.rn_prob_above(last_close, tp_px, Ty, rf, sigma); rw = Q.rn_prob_above(last_close, tp_px, Ty, mu, sigma)
    st.write(f"P(close above the target price {tp_px:,.1f}): **risk-neutral {rn:.1%}** (drift = r) vs **real-world {rw:.1%}** (drift = mu). "
             "The gap between the two is the compensation for bearing risk plus your drift assumption.")
    S_grid = np.linspace(last_close * 0.75, last_close * 1.25, 100)
    pf = go.Figure(go.Scatter(x=S_grid, y=cv["payoff"](S_grid) / last_close, name="capped trade payoff"))
    pf.add_trace(go.Scatter(x=S_grid, y=(S_grid - last_close) / last_close, name="plain stock", line=dict(dash="dot")))
    pf.update_layout(title="Payoff at the horizon (fraction of S0)", height=300, margin=dict(t=40), yaxis_tickformat=".0%"); st.plotly_chart(pf, width="stretch")
    st.subheader("Replicating portfolio (binomial tree)")
    nsteps = st.slider("Tree steps", 1, 6, 3)
    claim = st.selectbox("Claim", ["Call spread (long K=S0, short K=target)", "Capped trade (collar payoff)", "Call K=S0"])
    K1, K2_ = last_close, last_close * (1 + cfg.tp)
    pay = {"Call spread (long K=S0, short K=target)": lambda S: np.clip(S - K1, 0, K2_ - K1),
           "Capped trade (collar payoff)": lambda S: np.clip(S - last_close, -cfg.sl * last_close, cfg.tp * last_close),
           "Call K=S0": lambda S: np.maximum(S - K1, 0)}[claim]
    tr = Q.binomial_replication(last_close, pay, Ty, rf, sigma, nsteps)
    big = Q.binomial_replication(last_close, pay, Ty, rf, sigma, 400)
    a, b_, c, d_ = st.columns(4)
    a.metric("Delta (shares)", f"{tr['delta']:.3f}"); b_.metric("Bond position B", f"{tr['bond']:,.2f}")
    c.metric("Claim value now", f"{tr['price']:,.2f}"); d_.metric("Risk-neutral q (up)", f"{tr['q']:.3f}")
    st.caption(f"At the root, hold {tr['delta']:.3f} shares and {tr['bond']:,.2f} in bonds (negative = borrowing): that portfolio costs {tr['delta'] * last_close + tr['bond']:,.2f} "
               f"= the claim's value, and rebalancing at each node reproduces the payoff exactly, so no-arbitrage forces price = discounted q-expectation. "
               f"With 400 steps the value converges to {big['price']:,.2f}.")
    node = [{"step": i, "node": j, "stock": tr["S"][i][j], "claim value": tr["V"][i][j], **({"Delta": tr["D"][i][j], "bond B": tr["B"][i][j]} if i < nsteps else {})}
            for i in range(nsteps + 1) for j in range(i + 1)]
    st.dataframe(pd.DataFrame(node).set_index(["step", "node"]).style.format("{:,.3f}", na_rep="-"), width="stretch")
    bsc, bsp = Q.bs_price(last_close, K1, Ty, rf, sigma), Q.bs_price(last_close, K1, Ty, rf, sigma, "put")
    st.caption(f"Black-Scholes check at K = S0: call {bsc:,.2f}, put {bsp:,.2f}  (put-call parity: C - P = S0 - K*e^(-rT) = {last_close - K1 * np.exp(-rf * Ty):,.2f}).")

# ------------------------------------------------------------------ backtest
with tabs[5]:
    b, t = ev["baseline"], ev["taken"]
    st.write(f"Day-by-day, using only data available at each close ({len(bts)} stocks). Same trade definition as the ML strategies.")
    a, b_, c, d_ = st.columns(4)
    a.metric("Take every day", f"{b['avg']:+.2%} / trade", f"{b['n']:,} trades", delta_color="off")
    b_.metric("Strategy TAKE", f"{t['avg']:+.2%} / trade" if t["n"] else "no trades", f"{t['n']:,} trades, win {t['win_rate']:.0%}" if t["n"] else None, delta_color="off")
    c.metric("Within-stock AUC of score", f"{ev['auc']:.3f}")
    d_.metric("p-value vs shifted labels", f"{ev['p_value']:.3f}")
    st.caption(f"Null AUC (labels shifted in time, {ev['n_perm']} runs): {ev['null_mean']:.3f} ± {ev['null_sd']:.3f}. "
               "AUC near 0.5 or a large p-value = no demonstrated skill. Note: trade counts overlap heavily, so independent evidence is far smaller than 'n'.")
    if mc is None:
        st.warning(f"Only {len(trades)} trades survive the {S['max_pos']}-position limit - need 8 for a Monte Carlo.")
    else:
        i_ = mc["input"]
        st.write(f"**Monte Carlo** on {mc['n_input']} capped trades (win {i_['win_rate']:.0%}, avg {i_['avg']:+.2%}), {S['alloc']:.0%} of equity each, block bootstrap:")
        a, b_, c, d_ = st.columns(4)
        a.metric("Median final", f"{mc['final'][50]:+.1%}"); b_.metric("5th / 95th pct", f"{mc['final'][5]:+.0%} / {mc['final'][95]:+.0%}")
        c.metric("Chance of loss", f"{mc['p_loss']:.0%}"); d_.metric("Median max drawdown", f"{mc['maxdd'][50]:.1%}")
        x = np.arange(mc["fan"][50].size)
        f = go.Figure()
        f.add_trace(go.Scatter(x=x, y=mc["fan"][95], line=dict(width=0), showlegend=False))
        f.add_trace(go.Scatter(x=x, y=mc["fan"][5], fill="tonexty", line=dict(width=0), name="5-95%", fillcolor="rgba(100,150,250,0.25)"))
        f.add_trace(go.Scatter(x=x, y=mc["fan"][50], name="median")); f.add_hline(y=1.0, line_dash="dash")
        f.update_layout(height=300, margin=dict(t=10), xaxis_title="trade #"); st.plotly_chart(f, width="stretch")
    if len(ev["trades"]):
        st.write("Per stock:")
        g = ev["trades"].groupby("stock").agg(trades=("ret", "size"), win_rate=("ret", lambda x: (x > 0).mean()), avg_ret=("ret", "mean"))
        st.dataframe(g.style.format({"win_rate": "{:.0%}", "avg_ret": "{:+.2%}"}), width="stretch")

# ------------------------------------------------------------------ read this
with tabs[6]:
    st.markdown(f"""
**What the strategy does each day.** (1) Fit GARCH(1,1) to the last {cfg.window} daily log returns to forecast a time-varying volatility path, with an EWMA fallback if fitting fails. Estimate drift from the last {cfg.drift_window} days and use it only if its conventional t-statistic passes {cfg.t_gate:.1f}, otherwise assume zero. (2) Simulate {cfg.n_paths:,} {cfg.horizon}-day paths with a GARCH-volatility lognormal model and with a Markov-chain bootstrap, count
target / stop / time-out outcomes (with a Brownian-bridge correction so intraday crossings count). (3) Compare each engine's expected return with its own zero-drift benchmark.
(4) Optionally add the realised return of recent comparable trades. (5) TAKE if enough engines agree, the target is within {cfg.max_z:.1f} std-devs, and (for full confidence) the drift is significant.

**What I verified.** Closed-form barrier probability vs simulation; lognormal probabilities vs sampling; binomial replication = discounted risk-neutral value and converges to Black-Scholes;
Markov chi-square test finds memory only when it exists; the back-test has no look-ahead (truncation test).

**Honest results on synthetic controls (6-8 stocks, 3 years).** On random walks the rule mostly abstains (tens of trades out of ~3,600 days), which is correct.
On stocks with planted trends it did **not** show a statistically significant edge (AUC ~0.50, p >= 0.26) - much weaker than the ML models of strategies 1-2 on the same data, because a trailing average
reacts slowly to regime changes. Treat this page mainly as a **probability and risk toolkit** (calibrated target/stop probabilities, z-feasibility, claims view), and as a *filter* to combine
with the ML signal, not as a stand-alone money machine.

**Other limits.** Lognormal models understate fat tails; the Markov chain on 3-5 daily states usually finds no memory; European option replication ignores early exit; risk-free rate and volatility are inputs, not forecasts.
""")
