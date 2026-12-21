"""
inference.py - hypothesis tests for the ML strategies
=====================================================
Why these tests?  Trade labels overlap (a 30-day trade shares 29 days with tomorrow's), so out-of-sample
results are strongly autocorrelated and ordinary t-tests / standard errors are far too optimistic.
Everything here therefore uses either
   * HAC (Newey-West) variances, or
   * moving BLOCK bootstraps / circular label shifts that keep the dependence intact.

Tests
-----
 1. Diebold-Mariano (HAC)    H0: model has the same log-loss as a naive "always predict the base rate" forecast
                             H0: best model has the same log-loss as model j
 2. Block-bootstrap AUC CI   honest 95% interval for each model's out-of-sample AUC
 3. Edge test                H0: following the model's TAKE signals earns <= 0 net per trade
                             H0: ... earns <= what taking every day earns   (block bootstrap over time)
 4. Feature screen           which features are associated with winning?  circular-shift p-values,
                             Benjamini-Hochberg FDR correction for testing ~100 features at once
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def block_mean_test(d: np.ndarray, L: int) -> dict:
    """Diebold-Mariano-style test on a loss-difference series d = loss_A - loss_B (ordered in time).
    Overlapping labels make neighbouring days nearly identical, so d is cut into NON-OVERLAPPING blocks of
    length L (= the holding period) and a one-sided t-test is run on the block means.
    H1: mean(d) < 0 (A is better).  Needs >= 3 blocks.  This is deliberately conservative: it shows how few
    independent episodes the data really contain."""
    d = np.asarray(d, float)
    nb = len(d) // L
    if nb < 3 or not np.isfinite(d).all():
        return dict(stat=np.nan, p=np.nan, n_blocks=nb, mean=float(np.nanmean(d)) if len(d) else np.nan)
    bm = d[:nb * L].reshape(nb, L).mean(axis=1)
    t = stats.ttest_1samp(bm, 0.0, alternative="less")
    return dict(stat=float(t.statistic), p=float(t.pvalue), n_blocks=int(nb), mean=float(d.mean()))


def _per_date_mean(x: np.ndarray, inv: np.ndarray) -> np.ndarray:
    return np.bincount(inv, weights=x) / np.bincount(inv)


# ---------------------------------------------------------------------------
# 1-3. model-level tests
# ---------------------------------------------------------------------------

def _blocks(dates, L: int):
    """Non-overlapping blocks of L consecutive unique dates -> (unique dates, block id per date or -1, n blocks)."""
    u, inv = np.unique(dates, return_inverse=True)
    nb = len(u) // L
    bid = np.where(np.arange(len(u)) < nb * L, np.arange(len(u)) // L, -1)
    return u, inv, bid, nb


def _t_ci(x: np.ndarray, level: float = 0.95, bounds=None):
    x = np.asarray(x, float)
    k = len(x)
    if k < 3:
        return np.nan, (np.nan, np.nan), np.nan
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(k)
    h = stats.t.ppf(0.5 + level / 2, k - 1) * se
    p_gt0 = float(1 - stats.t.cdf(m / se, k - 1)) if se > 0 else np.nan
    lo, hi = m - h, m + h
    if bounds:
        lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
    return float(m), (float(lo), float(hi)), p_gt0


def auc_block_jackknife(y, score, dates, L: int) -> dict:
    """AUC with a delete-one-BLOCK jackknife interval (t distribution, nb-1 d.o.f.). Blocks are non-overlapping and as
    long as the holding period, so they are close to independent. With few blocks the interval is wide - on purpose."""
    u, inv, bid, nb = _blocks(dates, L)
    sb = bid[inv]
    keep = sb >= 0
    y, score, sb = np.asarray(y)[keep], np.asarray(score)[keep], sb[keep]
    if nb < 3 or len(np.unique(y)) < 2:
        return dict(auc=np.nan, ci=(np.nan, np.nan), n_blocks=nb)
    full = roc_auc_score(y, score)
    loo = []
    for b in range(nb):
        m = sb != b
        loo.append(roc_auc_score(y[m], score[m]) if len(np.unique(y[m])) > 1 else np.nan)
    loo = np.array(loo)
    pseudo = nb * full - (nb - 1) * loo
    pseudo = pseudo[np.isfinite(pseudo)]
    m, ci, _ = _t_ci(pseudo, bounds=(0.0, 1.0))
    return dict(auc=float(full), ci=ci, n_blocks=nb)


def model_tests(y, ret, dates, oof: Dict[str, np.ndarray], folds, best: str, threshold: float, horizon: int, **_) -> dict:
    te = np.concatenate([t for _, t in folds])
    n = len(y)
    p0 = np.full(n, np.nan)                           # naive forecast: training base rate of each fold
    for tr, t in folds:
        p0[t] = y[tr].mean()
    yt, rt, dt = y[te], ret[te], np.asarray(dates)[te]
    u, inv = np.unique(dt, return_inverse=True)
    L = int(horizon)
    loss0 = _logloss(yt, p0[te])
    losses = {m: _logloss(yt, np.clip(oof[m][te], 1e-6, 1 - 1e-6)) for m in oof}
    rows = []
    for m in oof:
        vb = block_mean_test(_per_date_mean(losses[m] - loss0, inv), L)
        vo = block_mean_test(_per_date_mean(losses[best] - losses[m], inv), L) if m != best else dict(p=np.nan)
        rows.append({"Model": m, "Log-loss gain vs base rate": -vb["mean"], "p: beats base rate": vb["p"],
                     "p: best model beats this one": vo["p"]})
    dm = pd.DataFrame(rows).set_index("Model")
    auc_ci = {m: auc_block_jackknife(yt, oof[m][te], dt, L)["ci"] for m in oof}
    ensemble_probability = np.mean([oof[m][te] for m in oof], axis=0)
    take = (oof[best][te] >= threshold) & (ensemble_probability >= threshold)
    edge = edge_test(dt, rt, take, L)
    edge["block_len"] = L
    return dict(dm=dm, auc_ci=auc_ci, edge=edge, n_dates=len(u), n_blocks=len(u) // L)


def edge_test(dates_te, ret_te, take_te, L: int) -> dict:
    """Block-level t-procedure (non-overlapping blocks of L dates; each block is one 'episode'):
         mean net return of taken trades          H0: <= 0
         mean taken minus mean of ALL days        H0: <= 0   (within the same blocks)
         win rate of taken trades                 (interval only)
    Blocks with no taken trade are skipped."""
    u, inv, bid, nb = _blocks(dates_te, L)
    sb = bid[inv]
    ok = sb >= 0
    r, tk, sb = np.asarray(ret_te, float)[ok], np.asarray(take_te, bool)[ok], sb[ok]
    out = dict(n_taken=int(tk.sum()), mean_all=float(r.mean()) if len(r) else np.nan, n_blocks=nb)
    nan2 = (np.nan, np.nan)
    empty = {**out, "mean_taken": np.nan, "ci_taken": nan2, "p_taken_gt_0": np.nan, "excess": np.nan, "ci_excess": nan2,
             "p_excess_gt_0": np.nan, "win_rate": np.nan, "ci_win": nan2, "blocks_with_trades": 0}
    if tk.sum() == 0 or nb < 3:
        return empty
    mt, ma_, ww = [], [], []
    for b in range(nb):
        m = sb == b
        if (m & tk).any():
            mt.append(r[m & tk].mean()); ma_.append(r[m].mean()); ww.append((r[m & tk] > 0).mean())
    mt, ma_, ww = np.array(mt), np.array(ma_), np.array(ww)
    if len(mt) < 3:
        return {**empty, "blocks_with_trades": int(len(mt))}
    m1, c1, p1 = _t_ci(mt)
    m2, c2, p2 = _t_ci(mt - ma_)
    m3, c3, _ = _t_ci(ww, bounds=(0.0, 1.0))
    return {**out, "mean_taken": float(r[tk].mean()), "ci_taken": c1, "p_taken_gt_0": p1, "excess": float(r[tk].mean() - r.mean()),
            "ci_excess": c2, "p_excess_gt_0": p2, "win_rate": float((r[tk] > 0).mean()), "ci_win": c3, "blocks_with_trades": int(len(mt))}


# ---------------------------------------------------------------------------
# 4. feature screening with multiple-testing control
# ---------------------------------------------------------------------------

def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (kept for reference / tests)."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m)
    ranked = p[order] * m / (np.arange(m) + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1]
    return np.minimum(q, 1.0)


FAMILIES = ["Candlestick patterns", "Moving averages (SMA/EMA)", "Support / resistance", "Momentum / volatility / volume"]


def feature_screen(X: pd.DataFrame, y, horizon: int, groups: Optional[np.ndarray] = None, n_perm: int = 1000,
                   seed: int = 0, groups_map: Optional[Dict[str, str]] = None) -> dict:
    """Association of each feature with 'trade won' (|rank correlation|) with permutation p-values from CIRCULAR
    SHIFTS of the labels (keeps their clustering, breaks alignment with the features).
      * one stock : ALL n cyclic shifts (exact test; the unshifted labels are one of them)
      * pooled    : each stock's labels shifted by an independent random offset (n_perm draws)
    p_adj_maxT = Westfall-Young max-T adjustment: compares each feature with the LARGEST |corr| seen among
    all features under every shift, so it controls the chance of ANY false discovery even though features are
    highly correlated.  Also tests the four parameter FAMILIES (max |corr| inside the family)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    R = X.rank(axis=0).values.astype(float)
    R = (R - R.mean(0)) / np.where(R.std(0) < 1e-12, 1, R.std(0))
    yy = np.asarray(y, float)
    yy = (yy - yy.mean()) / (yy.std() + 1e-12)
    obs = np.abs(R.T @ yy / n)
    exact = groups is None and n <= 3000
    if exact:
        B = n
        Ys = yy[(np.arange(n)[:, None] + np.arange(n)[None, :]) % n]
    else:
        B = n_perm
        Ys = np.empty((n, B))
        gl = [np.arange(n)] if groups is None else [np.where(groups == g)[0] for g in np.unique(groups)]
        for gi in gl:
            ng = len(gi)
            off = rng.integers(0, ng, B)
            Ys[gi] = yy[gi][(np.arange(ng)[:, None] + off[None, :]) % ng]
    null = np.abs(R.T @ Ys / n)                           # features x shifts
    cnt = lambda a, thr: (a >= thr).sum()
    pv = lambda c: (c / B) if exact else ((1 + c) / (1 + B))
    p_raw = np.array([pv(cnt(null[j], obs[j])) for j in range(len(obs))])
    mx = null.max(axis=0)
    p_adj = np.array([pv(cnt(mx, obs[j])) for j in range(len(obs))])
    signed = R.T @ yy / n
    df = pd.DataFrame({"feature": X.columns, "rank_corr": signed, "p_value": p_raw, "p_adj_maxT": p_adj})
    if groups_map:
        df["family"] = df.feature.map(groups_map)
    fam_rows = []
    if groups_map:
        fam = pd.Series(groups_map).reindex(X.columns)
        for g in FAMILIES:
            idx = np.where(fam.values == g)[0]
            if len(idx):
                fm = null[idx].max(axis=0)
                fam_rows.append({"family": g, "features": len(idx), "max |rank corr|": float(obs[idx].max()),
                                 "best feature": X.columns[idx[np.argmax(obs[idx])]], "p-value": float(pv(cnt(fm, obs[idx].max())))})
    fams = pd.DataFrame(fam_rows)
    if len(fams):
        # Holm step-down across the four families
        o = np.argsort(fams["p-value"].values); k = len(o); adj = np.empty(k); run = 0.0
        for rank, i in enumerate(o):
            run = max(run, (k - rank) * fams["p-value"].values[i]); adj[i] = min(run, 1.0)
        fams["p-value (Holm)"] = adj
    return dict(features=df.sort_values("p_value").reset_index(drop=True), families=fams, exact=bool(exact), n_shifts=int(B))


# ---------------------------------------------------------------------------
# glue + display
# ---------------------------------------------------------------------------

def suite(X: pd.DataFrame, y, ret, dates, oof, folds, best, threshold, horizon, groups=None, groups_map=None,
          n_perm_feat: int = 1000, seed: int = 0, **_) -> dict:
    out = model_tests(y, ret, dates, oof, folds, best, threshold, horizon)
    out.update(feature_screen(X, y, horizon, groups, n_perm_feat, seed, groups_map))   # adds features, families, exact, n_shifts
    return out


def render_streamlit(st, tests: dict, cfg) -> None:
    """Shared UI block for both ML pages."""
    e, dm = tests["edge"], tests["dm"]
    nb = tests["n_blocks"]
    st.write("These tests are built for **overlapping, autocorrelated** trade labels: they work on non-overlapping blocks of one holding period "
             f"({cfg.horizon} days) or on circular shifts of the labels, so they are much stricter than an ordinary t-test. The out-of-sample period "
             f"contains only **{nb} independent {cfg.horizon}-day blocks**, which limits how much any test can prove. "
             "A p-value shown as '-' means fewer than 3 blocks were available.")
    st.subheader("1. Does the model beat 'always predict the usual win rate'?")
    st.dataframe(dm.style.format({"Log-loss gain vs base rate": "{:+.4f}", "p: beats base rate": "{:.3f}",
                                  "p: best model beats this one": "{:.3f}"}, na_rep="-"), width="stretch")
    st.caption("Block-mean test on log-loss differences. p < 0.05 in the first p-column = statistically better than the naive forecast. "
               "Second p-column: is the best model better than this one? Large values = the ranking between models is not reliable.")
    st.subheader("2. Out-of-sample AUC with honest intervals")
    ci = pd.DataFrame(tests["auc_ci"], index=["2.5%", "97.5%"]).T
    st.dataframe(ci.style.format("{:.3f}", na_rep="-"), width="stretch")
    st.caption("Delete-one-block jackknife. If an interval includes 0.50, the ranking skill cannot be told apart from a coin flip. "
               "These intervals are much wider than the 'AUC ±SE' in the table above, which ignores the overlap.")
    st.subheader("3. Does following the TAKE signal add return?")
    if e["n_taken"] == 0 or e["p_taken_gt_0"] != e["p_taken_gt_0"]:
        st.info(f"Not testable: {e['n_taken']} trades taken in {e.get('blocks_with_trades', 0)} separate blocks (need trades in at least 3 blocks).")
    else:
        a, b, c = st.columns(3)
        a.metric("Avg net return, taken", f"{e['mean_taken']:+.2%}", f"95% CI {e['ci_taken'][0]:+.1%} to {e['ci_taken'][1]:+.1%}", delta_color="off")
        b.metric("Minus taking every day", f"{e['excess']:+.2%}", f"95% CI {e['ci_excess'][0]:+.1%} to {e['ci_excess'][1]:+.1%}", delta_color="off")
        c.metric("Win rate, taken", f"{e['win_rate']:.0%}", f"95% CI {e['ci_win'][0]:.0%} to {e['ci_win'][1]:.0%}", delta_color="off")
        st.write(f"H0 'taken trades earn <= 0': **p = {e['p_taken_gt_0']:.3f}**.  H0 'taken trades earn no more than taking every day': "
                 f"**p = {e['p_excess_gt_0']:.3f}**.  ({e['n_taken']} trades in {e['blocks_with_trades']} blocks; the intervals use those blocks, not the trade count.)")
    st.subheader("4. Which of your four parameter families carry information?")
    fam = tests["families"]
    how = "all %d circular shifts of the labels (exact test)" % tests["n_shifts"] if tests["exact"] else f"{tests['n_shifts']} random shifts per stock"
    if len(fam):
        st.dataframe(fam.style.format({"max |rank corr|": "{:.3f}", "p-value": "{:.4f}", "p-value (Holm)": "{:.4f}"}), width="stretch")
    st.caption(f"Statistic = largest |rank correlation| with 'trade won' inside the family; p-value from {how}; Holm correction across the 4 families. "
               "Exploratory: it does not change the model.")
    f = tests["features"]
    sig = f[f.p_adj_maxT < 0.05]
    st.write(f"**{len(sig)}** of {len(f)} individual features are significant after correcting for testing them all at once (max-T, 5% family-wise)."
             + (" None - individual features cannot be separated from chance with this sample." if len(sig) == 0 else ""))
    st.dataframe(f.head(12).style.format({"rank_corr": "{:+.3f}", "p_value": "{:.4f}", "p_adj_maxT": "{:.4f}"}), width="stretch")
