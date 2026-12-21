"""
algo_lab/engine.py
==================
End-to-end research engine for building a "take the trade / skip it" model
from OHLCV candles.

Pipeline
--------
 1. load_ohlcv()          read NSE-style or TradingView-style CSV (daily or intraday)
 2. build_dataset()       features on 1D, 1W (resampled from 1D) and optional 1H / 30m
                          - candlestick patterns   - SMA / EMA   - support / resistance
 3. triple_barrier()      label every day: would a trade hit +TP% before -SL% ?
 4. walk-forward CV       5 models, honest out-of-fold scores (no look-ahead, purged)
 5. report                latest-bar signal, trade plan, per-timeframe commentary

Everything is causal: a feature on day t only uses candles that were complete
at the close of day t.  `tests` in this repo verify that by truncating the data.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import inference as I
from validation import temporal_calibrated_predict
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

# =============================================================================
# 0. CONFIG
# =============================================================================


@dataclass
class Config:
    direction: str = "long"        # "long" or "short"
    tp: float = 0.10               # target, fraction of entry price
    sl: float = 0.10               # stop loss, fraction of entry price
    horizon: int = 30              # max holding period in daily bars
    cost: float = 0.002            # round-trip cost (brokerage+STT+slippage), fraction
    threshold: float = 0.55        # take trade if P(win) >= threshold
    epochs: int = 10000            # neural-net gradient-descent epochs
    lr: float = 0.05
    momentum: float = 0.9
    hidden: tuple = (16, 8)
    l2: float = 0.1
    null_perms: int = 30           # circular-shift significance test (0 = off)
    n_folds: int = 5
    min_train_frac: float = 0.45
    seed: int = 42
    holdout_fraction: float = 0.20
    calibration_fraction: float = 0.20


# =============================================================================
# 1. LOADING
# =============================================================================

_ALIASES = {
    "date": ["date", "time", "datetime", "timestamp", "day"],
    "open": ["open", "open price"],
    "high": ["high", "high price"],
    "low": ["low", "low price"],
    "close": ["close", "close price", "closing price", "adj close"],
    "volume": ["volume", "vol", "total traded quantity", "ttl trd qnty"],
    "vwap": ["vwap"],
    "w52h": ["52 week high", "52w high", "52 wk high"],
    "w52l": ["52 week low", "52w low", "52 wk low"],
}


def _norm(c: str) -> str:
    return " ".join(str(c).replace("_", " ").strip().lower().split())


def _to_num(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(),
                         errors="coerce")


def _parse_dates(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().all():  # unix epoch (TradingView "UNIX timestamp" export)
        unit = "ms" if num.abs().median() > 1e11 else "s"
        dt = pd.to_datetime(num.astype("int64"), unit=unit, utc=True)
        return dt.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    s = s.astype(str).str.strip()
    if s.str.contains(r"\d:\d\d.*(?:Z|[+-]\d\d:?\d\d)$", regex=True).mean() > 0.5:  # ISO time with UTC offset
        dt = pd.to_datetime(s, utc=True, errors="coerce")
        return dt.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M:%S", "%d-%b-%Y %H:%M:%S"):
        try:
            return pd.to_datetime(s, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=True)


def load_ohlcv(src, min_rows: int = 60) -> tuple[pd.DataFrame, list[str]]:
    """Read a CSV (path or uploaded file object) -> clean OHLCV DataFrame indexed by time.

    Handles NSE downloads ("1,320.60", "2,07,70,090", newest-first, DD-Mon-YYYY) and
    TradingView exports (unix or ISO time, lowercase headers).  Returns (df, warnings).
    """
    notes: list[str] = []
    raw = pd.read_csv(src, dtype=str)
    raw.columns = [_norm(c) for c in raw.columns]
    pick: dict[str, str] = {}
    for key, names in _ALIASES.items():
        for nm in names:
            if nm in raw.columns:
                pick[key] = nm
                break
    missing = [k for k in ("date", "open", "high", "low", "close") if k not in pick]
    if missing:
        raise ValueError(f"CSV is missing required column(s): {missing}. Found: {list(raw.columns)}")

    df = pd.DataFrame({"date": _parse_dates(raw[pick["date"]])})
    for k in ("open", "high", "low", "close", "volume", "vwap", "w52h", "w52l"):
        if k in pick:
            df[k] = _to_num(raw[pick[k]])
    if "volume" not in df:
        df["volume"] = np.nan
        notes.append("No volume column found - volume features disabled.")

    n0 = len(df)
    df = df.dropna(subset=["date", "open", "high", "low", "close"])
    if len(df) < n0:
        notes.append(f"Dropped {n0 - len(df)} rows with unreadable date/price.")
    bad = (df.high < df[["open", "close"]].max(axis=1) - 1e-9) | (df.low > df[["open", "close"]].min(axis=1) + 1e-9) \
        | (df.high < df.low) | (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    if bad.any():
        notes.append(f"Dropped {int(bad.sum())} rows with inconsistent OHLC.")
        df = df[~bad]
    df = df.sort_values("date")
    if df.date.duplicated().any():
        notes.append(f"Removed {int(df.date.duplicated().sum())} duplicate timestamps.")
        df = df.drop_duplicates("date", keep="last")
    df = df.set_index("date")
    if len(df) < min_rows:
        raise ValueError(f"Only {len(df)} usable rows - need at least {min_rows}.")
    return df, notes


def is_intraday(df: pd.DataFrame) -> bool:
    return bool((df.index != df.index.normalize()).any())


# =============================================================================
# 2. INDICATORS
# =============================================================================

def _rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out[(dn == 0) & up.notna()] = 100.0
    return out


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


# =============================================================================
# 3. CANDLESTICK PATTERNS  (all use only bars <= t)
# =============================================================================

BULLISH = ["hammer", "inverted_hammer", "dragonfly_doji", "bull_marubozu", "bull_engulfing",
           "bull_harami", "piercing_line", "morning_star", "three_white_soldiers"]
BEARISH = ["hanging_man", "shooting_star", "gravestone_doji", "bear_marubozu", "bear_engulfing",
           "bear_harami", "dark_cloud_cover", "evening_star", "three_black_crows"]
NEUTRAL = ["doji", "spinning_top"]
PATTERNS = NEUTRAL + BULLISH + BEARISH


def candle_patterns(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = df.open, df.high, df.low, df.close
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    top, bot = np.maximum(o, c), np.minimum(o, c)
    upper, lower = h - top, bot - l
    br = body / rng
    avg_body = body.rolling(10, min_periods=3).mean()
    long_body = body >= avg_body
    bull, bear = c > o, c < o

    # trend INTO the candle: close of previous bar vs 5 bars before it
    prior_down = c.shift(1) < c.shift(6)
    prior_up = c.shift(1) > c.shift(6)

    P: Dict[str, pd.Series] = {}
    doji = br <= 0.10
    P["doji"] = doji
    P["dragonfly_doji"] = doji & (lower >= 0.6 * rng) & (upper <= 0.1 * rng)
    P["gravestone_doji"] = doji & (upper >= 0.6 * rng) & (lower <= 0.1 * rng)
    P["spinning_top"] = (br > 0.10) & (br <= 0.30) & (upper >= body) & (lower >= body)

    small_top_shadow = upper <= 0.15 * rng
    small_bot_shadow = lower <= 0.15 * rng
    hammer_shape = (br > 0.10) & (br <= 0.40) & (lower >= 2 * body) & small_top_shadow
    star_shape = (br > 0.10) & (br <= 0.40) & (upper >= 2 * body) & small_bot_shadow
    P["hammer"] = hammer_shape & prior_down
    P["hanging_man"] = hammer_shape & prior_up
    P["inverted_hammer"] = star_shape & prior_down
    P["shooting_star"] = star_shape & prior_up
    P["bull_marubozu"] = (br >= 0.9) & bull
    P["bear_marubozu"] = (br >= 0.9) & bear

    po, pc_, ph, pl = o.shift(), c.shift(), h.shift(), l.shift()
    pbody, pbull, pbear = body.shift(), bull.shift(fill_value=False), bear.shift(fill_value=False)
    plong = long_body.shift(fill_value=False)
    ptop, pbot = np.maximum(po, pc_), np.minimum(po, pc_)
    pmid = (po + pc_) / 2

    P["bull_engulfing"] = pbear & bull & (o <= pc_) & (c >= po) & (body > pbody)
    P["bear_engulfing"] = pbull & bear & (o >= pc_) & (c <= po) & (body > pbody)
    P["bull_harami"] = pbear & plong & (top <= ptop) & (bot >= pbot) & (body < pbody) & (c >= o)
    P["bear_harami"] = pbull & plong & (top <= ptop) & (bot >= pbot) & (body < pbody) & (c <= o)
    P["piercing_line"] = pbear & plong & bull & (o <= pc_) & (c > pmid) & (c < po)
    P["dark_cloud_cover"] = pbull & plong & bear & (o >= pc_) & (c < pmid) & (c > po)

    # three-candle reversals: bar t-2, t-1 (star), t
    o2, c2, body2 = o.shift(2), c.shift(2), body.shift(2)
    long2 = long_body.shift(2, fill_value=False)
    star_mid = ((o + c) / 2).shift()
    star_body = body.shift()
    mid1 = (o2 + c2) / 2
    small_star = star_body <= 0.5 * body2
    P["morning_star"] = (c2 < o2) & long2 & small_star & (star_mid <= c2) & bull & (c > mid1)
    P["evening_star"] = (c2 > o2) & long2 & small_star & (star_mid >= c2) & bear & (c < mid1)

    o1, c1 = o.shift(), c.shift()
    P["three_white_soldiers"] = (bull & bull.shift(fill_value=False) & bull.shift(2, fill_value=False)
                                 & (c > c1) & (c1 > c2) & (o >= o1) & (o <= c1) & (o1 >= o2) & (o1 <= c2)
                                 & (upper <= 0.3 * body) & (upper.shift() <= 0.3 * body.shift()))
    P["three_black_crows"] = (bear & bear.shift(fill_value=False) & bear.shift(2, fill_value=False)
                              & (c < c1) & (c1 < c2) & (o <= o1) & (o >= c1) & (o1 <= o2) & (o1 >= c2)
                              & (lower <= 0.3 * body) & (lower.shift() <= 0.3 * body.shift()))

    out = pd.DataFrame({k: P[k].fillna(False).astype(int) for k in PATTERNS})
    out.index = df.index
    return out


# =============================================================================
# 4. SUPPORT / RESISTANCE  (pivot based, confirmed k bars late => no look-ahead)
# =============================================================================

def sr_levels(df: pd.DataFrame, k: int, lookback: int, tol: float = 0.006):
    """Nearest support below / resistance above the close at every bar.

    A swing high (low) at bar i needs k lower highs (higher lows) on each side, so it is
    only *known* from bar i+k onward.  Levels flip role automatically: a broken
    resistance below price becomes support.  `touches` = swing points within `tol` of the level.
    """
    h, l, c = df.high.values, df.low.values, df.close.values
    n = len(df)
    idx, lvl = [], []
    for i in range(k, n - k):
        if h[i] > h[i - k:i].max() and h[i] >= h[i + 1:i + k + 1].max():
            idx.append(i); lvl.append(h[i])
        if l[i] < l[i - k:i].min() and l[i] <= l[i + 1:i + k + 1].min():
            idx.append(i); lvl.append(l[i])
    order = np.argsort(idx, kind="stable")
    idx = np.asarray(idx, dtype=int)[order]
    lvl = np.asarray(lvl, dtype=float)[order]
    sup = np.full(n, np.nan); res = np.full(n, np.nan)
    st = np.zeros(n); rt = np.zeros(n)
    for t in range(n):
        lo = np.searchsorted(idx, t - lookback, "left")
        hi = np.searchsorted(idx, t - k, "right")
        L = lvl[lo:hi]
        if L.size == 0:
            continue
        below, above = L[L <= c[t]], L[L > c[t]]
        if below.size:
            sup[t] = below.max(); st[t] = (np.abs(L - sup[t]) / sup[t] <= tol).sum()
        if above.size:
            res[t] = above.min(); rt[t] = (np.abs(L - res[t]) / res[t] <= tol).sum()
    return (pd.Series(sup, df.index), pd.Series(res, df.index),
            pd.Series(st, df.index), pd.Series(rt, df.index))


# =============================================================================
# 5. FEATURES PER TIMEFRAME
# =============================================================================

TF_CFG = {
    #            sma              ema          rets        rsi  pivot_k lookback  hi/lo windows   cap
    "d":   dict(sma=(10, 20, 50), ema=(9, 21, 50), rets=(1, 5, 10, 20), rsi=14, k=3, lb=150, hl=(20, 50), cap=0.15, extras=True, macd=(12, 26, 9), atr=14, slope=5),
    "w":   dict(sma=(5, 10),      ema=(5, 10),     rets=(1, 4),         rsi=7,  k=2, lb=40,  hl=(8,),     cap=0.20, extras=False, macd=(4, 8, 3), atr=7, slope=2),
    "h1":  dict(sma=(10, 20, 50), ema=(9, 21, 50), rets=(1, 5, 10, 20), rsi=14, k=4, lb=300, hl=(20, 50), cap=0.05, extras=False, macd=(12, 26, 9), atr=14, slope=5),
    "m30": dict(sma=(10, 20, 50), ema=(9, 21, 50), rets=(1, 5, 10, 20), rsi=14, k=5, lb=400, hl=(20, 50), cap=0.04, extras=False, macd=(12, 26, 9), atr=14, slope=5),
}
TF_LABEL = {"d": "1 Day", "w": "1 Week", "h1": "1 Hour", "m30": "30 Min"}


def tf_features(df: pd.DataFrame, tf: str):
    """Features for one timeframe. Returns (features, groups, aux)."""
    cfg = TF_CFG[tf]
    p = tf + "_"
    o, h, l, c, v = df.open, df.high, df.low, df.close, df.volume
    F: Dict[str, pd.Series] = {}
    G: Dict[str, str] = {}
    A: Dict[str, pd.Series] = {"close": c}

    def add(name, s, group):
        F[p + name] = s.replace([np.inf, -np.inf], np.nan)
        G[p + name] = group

    atr = _atr(df, cfg["atr"])
    atr_pct = atr / c
    A["atr"] = atr

    # ---- 1. candlesticks ---------------------------------------------------
    pats = candle_patterns(df)
    nb, nr = pats[BULLISH].sum(axis=1), pats[BEARISH].sum(axis=1)
    rng = (h - l).replace(0, np.nan)
    add("pat_bull", nb, "Candlestick patterns")
    add("pat_bear", nr, "Candlestick patterns")
    add("pat_indecision", pats[NEUTRAL].max(axis=1), "Candlestick patterns")
    add("pat_net3", (nb - nr).rolling(3).sum(), "Candlestick patterns")
    add("body_signed", (c - o) / rng, "Candlestick patterns")
    add("upper_shadow", (h - np.maximum(o, c)) / rng, "Candlestick patterns")
    add("lower_shadow", (np.minimum(o, c) - l) / rng, "Candlestick patterns")
    add("range_atr", (h - l) / atr, "Candlestick patterns")
    for nm in PATTERNS:
        add("cp_" + nm, pats[nm], "Candlestick patterns")
        A["cp_" + nm] = pats[nm]

    # ---- 2. moving averages ------------------------------------------------
    smas = {n: c.rolling(n).mean() for n in cfg["sma"]}
    emas = {n: _ema(c, n) for n in cfg["ema"]}
    for n, s in smas.items():
        add(f"c_sma{n}", c / s - 1, "Moving averages (SMA/EMA)")
    for n, s in emas.items():
        add(f"c_ema{n}", c / s - 1, "Moving averages (SMA/EMA)")
    en = list(emas)
    for a, b in zip(en[:-1], en[1:]):
        add(f"ema{a}_{b}_spread", emas[a] / emas[b] - 1, "Moving averages (SMA/EMA)")
    add("ema_stack", sum(np.sign(emas[a] - emas[b]) for a, b in zip(en[:-1], en[1:])) / max(len(en) - 1, 1),
        "Moving averages (SMA/EMA)")
    mid_s = smas[cfg["sma"][1]]
    sl_ = cfg["slope"]
    add("sma_mid_slope", mid_s / mid_s.shift(sl_) - 1, "Moving averages (SMA/EMA)")
    add("ema_mid_slope", emas[en[1]] / emas[en[1]].shift(sl_) - 1, "Moving averages (SMA/EMA)")
    for nm, s in smas.items():
        A[f"sma{nm}"] = s
    for nm, s in emas.items():
        A[f"ema{nm}"] = s
    A["ema_f"], A["ema_m"] = emas[en[0]], emas[en[1]]
    A["ema_s"] = emas[en[2]] if len(en) > 2 else emas[en[1]]
    A["sma_m"] = mid_s

    # ---- momentum / volatility / volume (context) ---------------------------
    rsi = _rsi(c, cfg["rsi"])
    mf, ms, mg = cfg["macd"]
    macd = _ema(c, mf) - _ema(c, ms)
    hist = macd - macd.ewm(span=mg, adjust=False, min_periods=mg).mean()
    add("rsi", rsi, "Momentum / volatility / volume")
    add("macd_hist_pct", hist / c, "Momentum / volatility / volume")
    add("atr_pct", atr_pct, "Momentum / volatility / volume")
    for r in cfg["rets"]:
        add(f"ret{r}", c.pct_change(r), "Momentum / volatility / volume")
    A["rsi"], A["macd_hist"] = rsi, hist
    if v.notna().any() and (v.fillna(0) > 0).mean() > 0.5:
        add("vol_ratio20", v / v.rolling(20, min_periods=10).mean(), "Momentum / volatility / volume")
    if cfg["extras"]:
        if "vwap" in df and df.vwap.notna().all():
            add("vwap_dev", c / df.vwap - 1, "Momentum / volatility / volume")
        if "w52h" in df and df.w52h.notna().all():
            add("52wk_high", c / df.w52h - 1, "Support / resistance")
        if "w52l" in df and df.w52l.notna().all():
            add("52wk_low", c / df.w52l - 1, "Support / resistance")

    # ---- 3. support / resistance ----------------------------------------------
    sup, res, st, rt = sr_levels(df, cfg["k"], cfg["lb"])
    cap = cfg["cap"]
    sd = ((c - sup) / c).fillna(cap).clip(0, cap)
    rd = ((res - c) / c).fillna(cap).clip(0, cap)
    add("sup_dist", sd, "Support / resistance")
    add("res_dist", rd, "Support / resistance")
    add("sup_touches", st, "Support / resistance")
    add("res_touches", rt, "Support / resistance")
    add("sr_position", sd / (sd + rd).replace(0, np.nan), "Support / resistance")
    add("sup_dist_atr", (sd / atr_pct).clip(upper=15), "Support / resistance")
    add("res_dist_atr", (rd / atr_pct).clip(upper=15), "Support / resistance")
    for w in cfg["hl"]:
        add(f"d_hi{w}", c / h.rolling(w).max() - 1, "Support / resistance")
        add(f"d_lo{w}", c / l.rolling(w).min() - 1, "Support / resistance")
    pp = ((h + l + c) / 3).shift()
    add("c_pivot", c / pp - 1, "Support / resistance")
    add("c_R1", c / (2 * pp - l.shift()) - 1, "Support / resistance")
    add("c_S1", c / (2 * pp - h.shift()) - 1, "Support / resistance")
    A.update(sup_px=sup, res_px=res, sup_touch=st, res_touch=rt)

    return pd.DataFrame(F, index=df.index), G, pd.DataFrame(A, index=df.index)


def to_weekly(d: pd.DataFrame) -> pd.DataFrame:
    """Daily -> weekly OHLCV, indexed by the LAST TRADING DAY of each week (Mon-Fri weeks).
    A trailing, still-running week (data ends before Friday) is dropped."""
    key = d.index.to_period("W-FRI")
    g = d.groupby(key)
    w = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
              close=("close", "last"), volume=("volume", lambda x: x.sum(min_count=1)))
    w.index = pd.DatetimeIndex(d.index.to_series().groupby(key).last().values)
    if d.index[-1].weekday() < 4 and len(w) > 1:
        w = w.iloc[:-1]
    return w


@dataclass
class Dataset:
    X: pd.DataFrame
    groups: Dict[str, str]
    aux: Dict[str, pd.DataFrame]
    daily: pd.DataFrame
    notes: List[str] = field(default_factory=list)


def build_dataset(daily: pd.DataFrame, intraday: Optional[Dict[str, pd.DataFrame]] = None, min_flag: int = 4) -> Dataset:
    """Daily + weekly (+ optional 'h1' / 'm30') features, one row per trading day."""
    notes: List[str] = []
    Xd, G, Ad = tf_features(daily, "d")
    aux = {"d": Ad}
    parts = [Xd]

    wk = to_weekly(daily)
    Xw, Gw, Aw = tf_features(wk, "w")
    G.update(Gw); aux["w"] = Aw
    right = Xw.copy(); right["_wdate"] = Xw.index
    left = pd.DataFrame({"_date": daily.index})
    m = pd.merge_asof(left, right.reset_index(drop=True), left_on="_date", right_on="_wdate", direction="backward")
    m.index = daily.index
    parts.append(m.drop(columns=["_date", "_wdate"]))

    for tf, idf in (intraday or {}).items():
        if idf is None:
            continue
        if not is_intraday(idf):
            notes.append(f"{TF_LABEL[tf]} file looks like daily data (no time-of-day) - ignored.")
            continue
        Xi, Gi, Ai = tf_features(idf, tf)
        snap = Xi.groupby(Xi.index.normalize()).last()   # state at the last bar of each day
        snap = snap.reindex(daily.index)
        cover = snap.dropna().shape[0]
        first_ok = snap.dropna().index.min() if cover else None
        if cover == 0 or pd.isna(snap.iloc[-1]).any():
            notes.append(f"{TF_LABEL[tf]} data does not cover the latest daily bar - ignored.")
            continue
        notes.append(f"{TF_LABEL[tf]} features start {first_ok.date()} - earlier daily rows are not used for training.")
        parts.append(snap); G.update(Gi)
        aux[tf] = Ai

    X = pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan)
    # drop pattern flags that almost never fire (no information, only noise)
    drop = [c for c in X.columns if "_cp_" in c and X[c].sum() < min_flag]
    X = X.drop(columns=drop)
    for c in drop:
        G.pop(c, None)
    G = {k: v for k, v in G.items() if k in X.columns}
    return Dataset(X=X, groups=G, aux=aux, daily=daily, notes=notes)


# =============================================================================
# 6. LABELS - triple barrier (+TP / -SL / time-out), entry at NEXT bar's open
# =============================================================================

def triple_barrier(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Signal at close of bar t -> enter at open of t+1.  Walk forward up to `horizon` bars.
    * both barriers touched in one bar  -> assume the stop was hit first (conservative)
    * gap through a barrier             -> fill at the open, not at the barrier
    * no barrier within horizon         -> exit at the close of the last bar
    ret is net of round-trip cost.  Rows without a full horizon are NaN (unresolved).
    """
    o, h, l, c = df.open.values, df.high.values, df.low.values, df.close.values
    n, hz = len(df), cfg.horizon
    long = cfg.direction == "long"
    ret = np.full(n, np.nan); out = np.full(n, np.nan); held = np.full(n, np.nan)
    for t in range(n - 1):
        if t + hz > n - 1:
            break
        e = o[t + 1]
        if long:
            tp_px, sl_px = e * (1 + cfg.tp), e * (1 - cfg.sl)
        else:
            tp_px, sl_px = e * (1 - cfg.tp), e * (1 + cfg.sl)
        r, oc, hb = None, 0, hz
        for j in range(t + 1, t + hz + 1):
            hit_sl = (l[j] <= sl_px) if long else (h[j] >= sl_px)
            hit_tp = (h[j] >= tp_px) if long else (l[j] <= tp_px)
            if hit_sl:                                     # stop first (conservative)
                fill = min(o[j], sl_px) if long else max(o[j], sl_px)
                if j == t + 1:
                    fill = sl_px
                r = (fill / e - 1) if long else (1 - fill / e)
                oc, hb = -1, j - t
                break
            if hit_tp:
                fill = max(o[j], tp_px) if long else min(o[j], tp_px)
                if j == t + 1:
                    fill = tp_px
                r = (fill / e - 1) if long else (1 - fill / e)
                oc, hb = 1, j - t
                break
        if r is None:
            r = (c[t + hz] / e - 1) if long else (1 - c[t + hz] / e)
        ret[t], out[t], held[t] = r - cfg.cost, oc, hb
    lab = pd.DataFrame({"ret": ret, "outcome": out, "bars_held": held}, index=df.index)
    lab["y"] = np.where(lab.ret.isna(), np.nan, (lab.ret > 0).astype(float))
    return lab


# =============================================================================
# 7. MODELS
# =============================================================================

class NumpyMLP:
    """Feed-forward net  in -> tanh(h1) -> tanh(h2) -> sigmoid,  written from scratch.

    Loss  = mean binary cross-entropy + (l2/2)*sum(W^2)
    Back-propagation (n = batch size, p = prediction):
        dZ3 = (p - y)/n
        dW3 = A2^T dZ3 + l2*W3          dA2 = dZ3 W3^T      dZ2 = dA2 * (1 - A2^2)
        dW2 = A1^T dZ2 + l2*W2          dA1 = dZ2 W2^T      dZ1 = dA1 * (1 - A1^2)
        dW1 = X^T dZ1  + l2*W1
    Optimiser: full-batch gradient descent with momentum, `epochs` iterations.
    """

    def __init__(self, hidden=(16, 8), lr=0.05, momentum=0.9, epochs=10000, l2=0.1, seed=42, clip=5.0):
        self.hidden, self.lr, self.momentum = tuple(hidden), lr, momentum
        self.epochs, self.l2, self.seed, self.clip = epochs, l2, seed, clip

    # -- helpers ---------------------------------------------------------------
    def _init(self, d):
        rng = np.random.default_rng(self.seed)
        sizes = [d, *self.hidden, 1]
        self.W = [rng.normal(0, np.sqrt(1.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros((1, b)) for b in sizes[1:]]

    def _forward(self, X):
        acts = [X]
        for i in range(len(self.W) - 1):
            acts.append(np.tanh(acts[-1] @ self.W[i] + self.b[i]))
        z = acts[-1] @ self.W[-1] + self.b[-1]
        return acts, 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def _grads(self, X, y):
        acts, p = self._forward(X)
        n = X.shape[0]
        dZ = (p - y) / n
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in range(len(self.W) - 1, -1, -1):
            gW[i] = acts[i].T @ dZ + self.l2 * self.W[i]
            gb[i] = dZ.sum(axis=0, keepdims=True)
            if i > 0:
                dZ = (dZ @ self.W[i].T) * (1 - acts[i] ** 2)
        eps = 1e-12
        loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)) \
            + 0.5 * self.l2 * sum((w ** 2).sum() for w in self.W)
        return loss, gW, gb

    def _prep(self, X):
        return np.clip((np.asarray(X, float) - self.mu) / self.sd, -self.clip, self.clip)

    # -- API -------------------------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float).reshape(-1, 1)
        self.mu = X.mean(0); self.sd = X.std(0); self.sd[self.sd < 1e-9] = 1.0
        Xs = self._prep(X)
        self._init(Xs.shape[1])
        vW = [np.zeros_like(w) for w in self.W]; vb = [np.zeros_like(b) for b in self.b]
        self.loss_history_ = np.empty(self.epochs)
        for ep in range(self.epochs):
            loss, gW, gb = self._grads(Xs, y)
            self.loss_history_[ep] = loss
            for i in range(len(self.W)):
                vW[i] = self.momentum * vW[i] - self.lr * gW[i]
                vb[i] = self.momentum * vb[i] - self.lr * gb[i]
                self.W[i] += vW[i]; self.b[i] += vb[i]
        return self

    def predict_proba(self, X):
        _, p = self._forward(self._prep(X))
        p = p.ravel()
        return np.column_stack([1 - p, p])


class _Scaled:
    """sklearn estimator + StandardScaler (for linear model)."""
    def __init__(self, est):
        self.est, self.sc = est, StandardScaler()
    def fit(self, X, y):
        self.est.fit(np.clip(self.sc.fit_transform(X), -5, 5), y); return self
    def predict_proba(self, X):
        return self.est.predict_proba(np.clip(self.sc.transform(X), -5, 5))


MODEL_NAMES = ["Neural Net (NumPy, backprop+GD)", "Gradient Boosting", "Random Forest", "Extra Trees", "Logistic Regression"]


def make_model(name: str, cfg: Config):
    s = cfg.seed
    if name.startswith("Neural"):
        return NumpyMLP(cfg.hidden, cfg.lr, cfg.momentum, cfg.epochs, cfg.l2, s)
    if name == "Gradient Boosting":
        return GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.7,
                                          min_samples_leaf=5, random_state=s)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=400, max_depth=4, min_samples_leaf=5, max_features="sqrt",
                                      n_jobs=-1, random_state=s)
    if name == "Extra Trees":
        return ExtraTreesClassifier(n_estimators=400, max_depth=4, min_samples_leaf=5, max_features="sqrt",
                                    n_jobs=-1, random_state=s)
    if name == "Logistic Regression":
        return _Scaled(LogisticRegression(C=0.1, max_iter=5000))
    raise KeyError(name)


# =============================================================================
# 8. EVALUATION
# =============================================================================

def trade_stats(ret: np.ndarray) -> dict:
    ret = np.asarray(ret, float)
    if ret.size == 0:
        return dict(n=0, win_rate=np.nan, avg=np.nan, total=np.nan, profit_factor=np.nan)
    gp, gl = ret[ret > 0].sum(), -ret[ret < 0].sum()
    return dict(n=int(ret.size), win_rate=float((ret > 0).mean()), avg=float(ret.mean()),
                total=float(ret.sum()), profit_factor=float(gp / gl) if gl > 0 else (np.inf if gp > 0 else np.nan))


def auc_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley-McNeil standard error of an AUC."""
    if n_pos == 0 or n_neg == 0 or np.isnan(auc):
        return np.nan
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    return float(np.sqrt((auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)))


def walk_forward_splits(n: int, n_folds: int, min_train_frac: float, purge: int):
    start = int(n * min_train_frac)
    edges = np.linspace(start, n, n_folds + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        tr = np.arange(0, max(0, a - purge))
        if len(tr) >= 30 and b > a:
            yield tr, np.arange(a, b)


@dataclass
class Result:
    cfg: Config
    dataset: Dataset
    labels: pd.DataFrame
    X: pd.DataFrame                 # labelled training rows
    y: np.ndarray
    ret: np.ndarray
    oof: Dict[str, pd.Series]       # out-of-fold probabilities per model
    table: pd.DataFrame             # model comparison
    best: str
    live_proba: Dict[str, float]
    train_stats: Dict[str, dict]
    nn_loss: np.ndarray
    nn_fold_loss: List[np.ndarray]
    importance: pd.Series
    group_importance: pd.Series
    verdict: dict
    notes: List[str]
    null_test: Optional[dict] = None
    tests: Optional[dict] = None
    holdout_summary: Optional[dict] = None


def run_pipeline(daily: pd.DataFrame, intraday: Optional[Dict[str, pd.DataFrame]] = None,
                 cfg: Optional[Config] = None, progress: Optional[Callable[[float, str], None]] = None) -> Result:
    """Fit on a development period, score a chronological holdout, then refit for the live signal."""
    cfg=cfg or Config(); say=progress or (lambda f,m:None)
    if is_intraday(daily):
        raise ValueError("The main file must be DAILY data. Put 1H / 30m files in the intraday slots.")
    say(0.02,"Building causal features (candles, indicators, support/resistance, 1D+1W...)")
    ds=build_dataset(daily,intraday); lab=triple_barrier(daily,cfg)
    valid=ds.X.notna().all(axis=1)
    if not valid.iloc[-1]:
        bad=ds.X.columns[ds.X.iloc[-1].isna()].tolist()
        raise ValueError(f"Latest bar has missing features {bad[:5]} - need more history.")
    mask=valid & lab.y.notna()
    X_all,y_all,ret_all=ds.X[mask],lab.y[mask].values.astype(int),lab.ret[mask].values
    notes=list(ds.notes)
    if len(X_all)<120:
        raise ValueError(f"Only {len(X_all)} labelled samples after warm-up/horizon - need ~120+ for development and holdout.")
    if y_all.sum()<20 or (1-y_all).sum()<20:
        raise ValueError("Fewer than 20 samples in one class - calibration and validation would be unreliable.")
    hold_n=max(30,int(np.ceil(len(X_all)*cfg.holdout_fraction)))
    if hold_n>=len(X_all)-80:
        raise ValueError("Not enough labelled observations for both a development period and final holdout.")
    # Keep a full holding-period gap so development labels cannot resolve inside holdout bars.
    dev_n=len(X_all)-hold_n-cfg.horizon
    if dev_n<80: raise ValueError("Not enough development data after purging the holdout boundary.")
    hold_start=dev_n+cfg.horizon
    X_dev,y_dev,ret_dev=X_all.iloc[:dev_n],y_all[:dev_n],ret_all[:dev_n]
    X_hold,y_hold,ret_hold=X_all.iloc[hold_start:],y_all[hold_start:],ret_all[hold_start:]
    Xdv=X_dev.values
    notes.append(f"{len(X_all):,} labelled observations: {len(X_dev):,} development and {len(X_hold):,} final holdout observations ({X_hold.index[0].date()} to {X_hold.index[-1].date()}).")
    notes.append(f"Overlapping labels mean the development period represents roughly {max(1,len(X_dev)//cfg.horizon)} non-overlapping {cfg.horizon}-bar episodes.")

    splits=list(walk_forward_splits(len(X_dev),cfg.n_folds,cfg.min_train_frac,purge=cfg.horizon+1))
    if not splits: raise ValueError("Not enough development data for purged walk-forward folds.")
    oof={m:np.full(len(X_dev),np.nan) for m in MODEL_NAMES}
    nn_fold_loss=[]; total=len(splits)*len(MODEL_NAMES)+len(MODEL_NAMES); done=0
    for f,(tr,te) in enumerate(splits,1):
        for m in MODEL_NAMES:
            say(0.05+0.62*done/total,f"Fold {f}/{len(splits)} - calibrated {m}")
            if len(np.unique(y_dev[tr]))<2:
                oof[m][te]=float(y_dev[tr][0])
            else:
                p,fold_model,_=temporal_calibrated_predict(
                    lambda m=m:make_model(m,cfg),Xdv[tr],y_dev[tr],Xdv[te],
                    calibration_fraction=cfg.calibration_fraction)
                oof[m][te]=p
                if m.startswith("Neural"): nn_fold_loss.append(fold_model.loss_history_)
            done+=1

    test_idx=np.concatenate([te for _,te in splits])
    y_cv,r_cv=y_dev[test_idx],ret_dev[test_idx]
    base=trade_stats(r_cv); rows=[]
    for m in MODEL_NAMES:
        p=oof[m][test_idx]; auc=roc_auc_score(y_cv,p) if len(np.unique(y_cv))>1 else np.nan
        st=trade_stats(r_cv[p>=cfg.threshold])
        rows.append({"Model":m,"AUC":auc,"AUC ±SE":auc_se(auc,int(y_cv.sum()),int((1-y_cv).sum())),
                     "Log-loss":log_loss(y_cv,np.clip(p,1e-6,1-1e-6),labels=[0,1]),"Brier":brier_score_loss(y_cv,p),
                     "Trades taken":st["n"],"Win rate":st["win_rate"],"Avg net return/trade":st["avg"],
                     "Profit factor":st["profit_factor"]})
    table=pd.DataFrame(rows).set_index("Model")
    best=table.sort_values(["AUC","Log-loss"],ascending=[False,True]).index[0]
    pmean_cv=np.mean([oof[m][test_idx] for m in MODEL_NAMES],axis=0)
    take_cv=(oof[best][test_idx]>=cfg.threshold)&(pmean_cv>=cfg.threshold)
    strategy_stats=trade_stats(r_cv[take_cv])

    # Final chronological holdout: neither model selection nor calibration sees these rows.
    hp={}; hrows=[]
    for m in MODEL_NAMES:
        say(0.68+0.10*len(hp)/len(MODEL_NAMES),f"Final holdout - {m}")
        p,_,_=temporal_calibrated_predict(lambda m=m:make_model(m,cfg),Xdv,y_dev,X_hold.values,
                                           calibration_fraction=cfg.calibration_fraction)
        hp[m]=p; auc=roc_auc_score(y_hold,p) if len(np.unique(y_hold))>1 else np.nan
        hrows.append({"Model":m,"AUC":auc,"Log-loss":log_loss(y_hold,np.clip(p,1e-6,1-1e-6),labels=[0,1]),
                      "Brier":brier_score_loss(y_hold,p)})
    hold_table=pd.DataFrame(hrows).set_index("Model")
    pmean_hold=np.mean(list(hp.values()),axis=0)
    take_hold=(hp[best]>=cfg.threshold)&(pmean_hold>=cfg.threshold)
    hold_stats=trade_stats(ret_hold[take_hold])
    holdout_summary={"start":X_hold.index[0].date().isoformat(),"end":X_hold.index[-1].date().isoformat(),
        "samples":int(len(X_hold)),"best_model":best,"best_auc":float(hold_table.loc[best,"AUC"]),
        "ensemble_brier":float(brier_score_loss(y_hold,pmean_hold)),
        "ensemble_log_loss":float(log_loss(y_hold,np.clip(pmean_hold,1e-6,1-1e-6),labels=[0,1])),
        "take_stats":hold_stats,"baseline":trade_stats(ret_hold),"threshold":float(cfg.threshold),
        "model_table":hold_table,"strategy_gate":"best-model probability AND ensemble-mean probability"}

    # Refit on all matured labels only after the independent holdout score has been computed.
    live={}; tstats={}; fitted={}; nn_loss=np.array([])
    x_live=ds.X.iloc[[-1]].values
    for i,m in enumerate(MODEL_NAMES):
        say(0.80+0.16*i/len(MODEL_NAMES),f"Final live fit - {m}")
        plive,mdl,_=temporal_calibrated_predict(lambda m=m:make_model(m,cfg),X_all.values,y_all,x_live,
                                                 calibration_fraction=cfg.calibration_fraction)
        fitted[m]=mdl; live[m]=float(plive[0])
        ptr=mdl.predict_proba(X_all.values)[:,1]
        tstats[m]={"in_sample_auc":roc_auc_score(y_all,ptr),
                   "in_sample_acc":float(((ptr>=0.5)==y_all).mean())}
        if m.startswith("Neural"): nn_loss=mdl.loss_history_
    notes.append("Probabilities use chronological Platt calibration where the calibration tail contains both classes; otherwise raw probabilities are retained.")
    imp=pd.concat([pd.Series(fitted[m].feature_importances_,X_all.columns)
                   for m in ("Random Forest","Gradient Boosting")],axis=1).mean(axis=1)
    imp=(imp/imp.sum()).sort_values(ascending=False)
    gi=imp.groupby(lambda c:ds.groups.get(c,"Other")).sum().sort_values(ascending=False)
    oof_series={m:pd.Series(oof[m],index=X_dev.index) for m in MODEL_NAMES}
    null=None
    if cfg.null_perms>0:
        say(0.97,"Significance test: circularly shifting development labels...")
        ref=best if not best.startswith("Neural") else "Logistic Regression"
        null=shift_null_test(Xdv,y_dev,splits,ref,cfg,cfg.null_perms)
    verdict=decide(cfg,live,table,best,base,null,strategy_stats=strategy_stats)
    tests=I.suite(X_dev,y_dev,ret_dev,X_dev.index.values,oof,splits,best,cfg.threshold,cfg.horizon,
                  groups_map=ds.groups,seed=cfg.seed)
    say(1.0,"Done")
    return Result(cfg,ds,lab,X_dev,y_dev,ret_dev,oof_series,table,best,live,tstats,nn_loss,nn_fold_loss,
                  imp,gi,verdict,notes,null,tests,holdout_summary)

def shift_null_test(Xv, y, splits, model_name: str, cfg: Config, n_perm: int, groups=None) -> dict:
    """Is the out-of-fold AUC better than chance *given how clustered the labels are*?
    Labels are rolled by a random offset (>= horizon), which keeps their autocorrelation and
    base rate but breaks their alignment with the features.  p = share of shifted runs that score
    at least as well as the real run.  Tree ensembles use 100 trees here for speed."""
    rng = np.random.default_rng(cfg.seed)
    te = np.concatenate([t for _, t in splits])

    def auc_for(yy):
        p = np.full(len(yy), np.nan)
        for tr, t in splits:
            if len(np.unique(yy[tr])) < 2:
                p[t] = yy[tr][0]; continue
            mdl = make_model(model_name, cfg)
            if hasattr(mdl, "set_params"):
                mdl.set_params(n_estimators=min(100, mdl.get_params().get("n_estimators", 100)))
            p[t] = mdl.fit(Xv[tr], yy[tr]).predict_proba(Xv[t])[:, 1]
        return roc_auc_score(yy[te], p[te]) if len(np.unique(yy[te])) > 1 else np.nan

    def shifted():
        if groups is None:
            return np.roll(y, int(rng.integers(cfg.horizon + 10, len(y) - cfg.horizon - 10)))
        yy = y.copy()                      # pooled: roll each stock's labels separately
        for g in np.unique(groups):
            idx = np.where(groups == g)[0]
            lo, hi = cfg.horizon + 10, len(idx) - cfg.horizon - 10
            if hi > lo:
                yy[idx] = np.roll(y[idx], int(rng.integers(lo, hi)))
        return yy

    real = auc_for(y)
    nulls = np.array([auc_for(shifted()) for _ in range(n_perm)])
    nulls = nulls[~np.isnan(nulls)]
    return dict(model=model_name, real_auc=float(real), null_mean=float(nulls.mean()), null_max=float(nulls.max()),
                null_sd=float(nulls.std()), p_value=float((1 + (nulls >= real).sum()) / (1 + len(nulls))), n_perm=len(nulls))


def decide(cfg: Config, live: dict, table: pd.DataFrame, best: str, base: dict, null: Optional[dict] = None,
           strategy_stats: Optional[dict] = None) -> dict:
    p_best = live[best]
    p_mean = float(np.mean(list(live.values())))
    votes = sum(p >= cfg.threshold for p in live.values())
    row = table.loc[best]
    stats = strategy_stats or {"n": int(row["Trades taken"]), "avg": float(row["Avg net return/trade"])}
    validated = bool(row["AUC"] >= 0.55 and stats["n"] >= 5 and stats["avg"] > base["avg"]
                     and stats["avg"] > 0 and (null is None or null["p_value"] <= 0.10))
    fire = p_best >= cfg.threshold and p_mean >= cfg.threshold
    if fire and validated:
        action, conf = "TAKE", "Model passed walk-forward validation"
    elif fire:
        action, conf = "TAKE (LOW CONFIDENCE)", "Models agree, but the best model did NOT show a validated edge out-of-sample"
    else:
        action, conf = "SKIP", "Probability below threshold" if p_best < cfg.threshold else "Ensemble average below threshold"
    return dict(action=action, reason=conf, p_best=p_best, p_mean=p_mean, votes=int(votes), n_models=len(live),
                validated=validated, baseline=base, strategy_stats=stats,
                null_p=None if null is None else null['p_value'])


# =============================================================================
# 9. REPORT HELPERS
# =============================================================================

def timeframe_state(aux: pd.DataFrame, tf: str) -> dict:
    r = aux.iloc[-1]
    score = int(r.close > r.ema_m) + int(r.ema_f > r.ema_m) + int(r.close > r.sma_m) + int(r.rsi > 50) + int(r.macd_hist > 0)
    trend = "Bullish" if score >= 4 else "Bearish" if score <= 1 else "Mixed / sideways"
    names = lambda row: [n for n in PATTERNS if row.get("cp_" + n, 0) == 1]
    recent = {}
    for lag, lab in ((0, "latest bar"), (1, "previous bar"), (2, "2 bars ago")):
        if len(aux) > lag:
            pts = names(aux.iloc[-1 - lag])
            if pts:
                recent[lab] = pts
    return dict(tf=TF_LABEL[tf], date=aux.index[-1], close=float(r.close), trend=trend, score=score,
                ema_f=float(r.ema_f), ema_m=float(r.ema_m), ema_s=float(r.ema_s), sma_m=float(r.sma_m),
                rsi=float(r.rsi), macd_hist=float(r.macd_hist), atr=float(r.atr),
                support=None if pd.isna(r.sup_px) else float(r.sup_px),
                resistance=None if pd.isna(r.res_px) else float(r.res_px),
                sup_touch=int(r.sup_touch), res_touch=int(r.res_touch), patterns=recent)


def trade_plan(res: Result) -> dict:
    cfg, d = res.cfg, res.dataset.daily
    last = float(d.close.iloc[-1])
    long = cfg.direction == "long"
    tp = last * (1 + cfg.tp) if long else last * (1 - cfg.tp)
    sl = last * (1 - cfg.sl) if long else last * (1 + cfg.sl)
    st = timeframe_state(res.dataset.aux["d"], "d")
    atr_pct = st["atr"] / last
    notes = []
    sup, rsi_ = st["support"], st["resistance"]
    if long:
        if rsi_ and rsi_ < tp:
            notes.append(f"Resistance {rsi_:,.1f} is only {rsi_ / last - 1:+.1%} away ({st['res_touch']} touches) - well before the {tp:,.1f} target.")
        if sup and sup > sl:
            notes.append(f"Nearest support {sup:,.1f} is {sup / last - 1:+.1%} away ({st['sup_touch']} touches); a break of it would be an early warning before the stop at {sl:,.1f}.")
    else:
        if sup and sup > tp:
            notes.append(f"Support {sup:,.1f} is {sup / last - 1:+.1%} away - well before the {tp:,.1f} target.")
        if rsi_ and rsi_ < sl:
            notes.append(f"Nearest resistance {rsi_:,.1f} is {rsi_ / last - 1:+.1%} away; a break of it is an early warning before the stop at {sl:,.1f}.")
    notes.append(f"A {cfg.tp:.0%} move is about {cfg.tp / atr_pct:.1f} x the daily ATR ({atr_pct:.2%}); expect it to take weeks, "
                 f"and ~{(1 - res.y.mean()):.0%} of past signals in this file did not end in profit.")
    return dict(direction=cfg.direction, ref_price=last, tp=tp, sl=sl, atr_pct=atr_pct, horizon=cfg.horizon, notes=notes,
                outcome_counts=res.labels.outcome.value_counts().rename({1: "TP hit", -1: "SL hit", 0: "Time-out"}).to_dict())


def format_text_report(res: Result) -> str:
    cfg, v = res.cfg, res.verdict
    L = []
    d = res.dataset.daily
    L.append("=" * 78)
    L.append(f"DATA   {d.index[0].date()} -> {d.index[-1].date()}   {len(d)} daily bars   last close {d.close.iloc[-1]:,.2f}")
    for n in res.notes:
        L.append(f"  note: {n}")
    L.append("")
    L.append(f"SIGNAL  ->  {v['action']}   ({cfg.direction}, TP {cfg.tp:.0%} / SL {cfg.sl:.0%}, max {cfg.horizon} bars)")
    L.append(f"  best model: {res.best} | P(win)={v['p_best']:.1%} | ensemble mean {v['p_mean']:.1%} | threshold {cfg.threshold:.0%}")
    L.append(f"  votes >= threshold: {v['votes']}/{v['n_models']}   -> {v['reason']}")
    L.append("")
    plan = trade_plan(res)
    L.append(f"TRADE PLAN  entry ~ next open (ref {plan['ref_price']:,.2f})  TP {plan['tp']:,.2f}  SL {plan['sl']:,.2f}")
    for n in plan["notes"]:
        L.append(f"  - {n}")
    L.append("")
    L.append("TIMEFRAMES")
    for tf, a in res.dataset.aux.items():
        s = timeframe_state(a, tf)
        sup = f"{s['support']:,.1f}" if s["support"] else "n/a"
        rs = f"{s['resistance']:,.1f}" if s["resistance"] else "n/a"
        L.append(f"  {s['tf']:7s} {s['trend']:17s} close {s['close']:,.1f} | EMA fast/mid/slow {s['ema_f']:,.1f}/{s['ema_m']:,.1f}/{s['ema_s']:,.1f}"
                 f" | RSI {s['rsi']:.0f} | support {sup} / resistance {rs}")
        for k, pts in s["patterns"].items():
            L.append(f"          candles ({k}): {', '.join(pts)}")
    L.append("")
    L.append("MODEL COMPARISON (walk-forward, out-of-fold, purged)")
    t = res.table.copy()
    for c in ("AUC", "AUC ±SE", "Log-loss", "Brier"):
        t[c] = t[c].map("{:.3f}".format)
    for c in ("Win rate", "Avg net return/trade"):
        t[c] = t[c].map(lambda x: "n/a" if pd.isna(x) else f"{x:.1%}")
    t["Profit factor"] = t["Profit factor"].map(lambda x: "n/a" if pd.isna(x) else f"{x:.2f}")
    L.append(t.to_string())
    b = v["baseline"]
    L.append(f"  baseline (take every signal in the test zone): n={b['n']} win {b['win_rate']:.1%} avg {b['avg']:.2%}")
    if res.null_test:
        n_ = res.null_test
        L.append(f"  significance ({n_['model']}, {n_['n_perm']} circular label shifts): real AUC {n_['real_auc']:.3f} vs null "
                 f"{n_['null_mean']:.3f}+-{n_['null_sd']:.3f} (max {n_['null_max']:.3f}) -> p = {n_['p_value']:.3f}")
    L.append("  live P(win): " + " | ".join(f"{m.split(' (')[0]} {p:.1%}" for m, p in res.live_proba.items()))
    L.append("")
    L.append("WHAT DRIVES THE MODELS (importance share by parameter group)")
    for g, x in res.group_importance.items():
        L.append(f"  {g:34s} {x:.1%}")
    L.append("  top features: " + ", ".join(f"{k} ({x:.1%})" for k, x in res.importance.head(8).items()))
    L.append("=" * 78)
    return "\n".join(L)


# =============================================================================
# 10. MULTI-STOCK POOLED TRAINING  +  MONTE CARLO
# =============================================================================

def make_synthetic_universe(n_stocks: int = 8, years: float = 3.0, seed: int = 1, regimes: bool = False) -> Dict[str, pd.DataFrame]:
    """DEMO / TEST DATA ONLY - not real prices.
    regimes=False : pure random walk (no edge exists)   -> negative control, model should find AUC ~ 0.5
    regimes=True  : drift flips between up/down trends   -> positive control, model should find an edge"""
    rng = np.random.default_rng(seed)
    n = int(252 * years)
    idx = pd.bdate_range("2021-01-01", periods=n)
    out = {}
    for k in range(n_stocks):
        vol = rng.uniform(0.012, 0.02)
        drift = np.zeros(n)
        if regimes:
            i = 0; sign = rng.choice([-1, 1])
            while i < n:
                L = int(rng.integers(60, 180)); drift[i:i + L] = sign * rng.uniform(0.0015, 0.0035); sign *= -1; i += L
        r = drift + rng.normal(0, vol, n)
        close = 1000 * np.exp(np.cumsum(r))
        prev = np.r_[1000.0, close[:-1]]
        op = prev * (1 + rng.normal(0, vol * 0.3, n))
        hi = np.maximum(op, close) * (1 + np.abs(rng.normal(0, vol * 0.5, n)))
        lo = np.minimum(op, close) * (1 - np.abs(rng.normal(0, vol * 0.5, n)))
        out[f"SYN{k + 1}"] = pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close,
                                           "volume": rng.integers(1_000_000, 5_000_000, n).astype(float)}, index=idx)
    return out


def _date_folds(dates: np.ndarray, cfg: Config, min_train: int = 60):
    """Walk-forward folds on CALENDAR dates, shared by all stocks (purged by the holding period)."""
    ud = np.unique(dates)
    edges = np.linspace(int(len(ud) * cfg.min_train_frac), len(ud), cfg.n_folds + 1).astype(int)
    purge = pd.Timedelta(days=int((cfg.horizon + 1) * 1.6))
    folds = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        t0 = ud[a]; t1 = ud[b] if b < len(ud) else None
        te = np.where((dates >= t0) & ((dates < t1) if t1 is not None else True))[0]
        tr = np.where(dates < t0 - purge)[0]
        if len(tr) >= min_train and len(te):
            folds.append((tr, te))
    return folds


@dataclass
class MultiResult:
    cfg: Config
    names: List[str]
    pool_size: int
    table: pd.DataFrame
    best: str
    live: pd.DataFrame            # P(win) per stock x model
    signals: pd.DataFrame         # per-stock verdict
    stock_table: pd.DataFrame     # per-stock out-of-fold quality (best model)
    trades: pd.DataFrame          # out-of-fold trades the best model would have taken
    baseline: dict
    null_test: Optional[dict]
    importance: pd.Series
    group_importance: pd.Series
    nn_loss: np.ndarray
    notes: List[str]
    tests: Optional[dict] = None
    holdout_summary: Optional[dict] = None


def run_multi(stocks: Dict[str, pd.DataFrame], cfg: Optional[Config] = None,
              progress: Optional[Callable[[float, str], None]] = None) -> MultiResult:
    """Pooled multi-stock model with date-aligned holdout, temporal calibration and matched trade gates."""
    cfg=cfg or Config(); say=progress or (lambda f,m:None); notes=[]
    built={}
    for i,(name,df) in enumerate(stocks.items()):
        say(0.02+0.08*i/max(len(stocks),1),f"Features: {name}")
        if is_intraday(df): raise ValueError(f"{name}: daily data required in multi-stock mode.")
        built[name]=(build_dataset(df,None,min_flag=0),triple_barrier(df,cfg))
    common=None
    for ds,_ in built.values(): common=set(ds.X.columns) if common is None else common&set(ds.X.columns)
    first=next(iter(built.values()))[0]; cols=[c for c in first.X.columns if c in common]
    groups={}; parts=[]; live_rows={}; last_close={}
    for name,(ds,lab) in built.items():
        X=ds.X[cols]; valid=X.notna().all(axis=1); mask=valid&lab.y.notna()
        if not valid.iloc[-1] or mask.sum()<40:
            notes.append(f"{name}: skipped (too little history after warm-up, or latest bar incomplete)."); continue
        P=X[mask].copy()
        P["_stock"],P["_y"],P["_ret"],P["_date"]=name,lab.y[mask].values,lab.ret[mask].values,P.index
        P["_held"]=lab.bars_held[mask].values
        parts.append(P); live_rows[name]=X.iloc[[-1]]; last_close[name]=float(ds.daily.close.iloc[-1]); groups.update(ds.groups)
    if not parts: raise ValueError("No stock had enough usable history.")
    pool=pd.concat(parts).sort_values(["_date","_stock"],kind="stable").reset_index(drop=True)
    feat=[c for c in cols if not ("_cp_" in c and pool[c].sum()<4)]
    X_all=pool[feat].values; y_all=pool["_y"].values.astype(int); ret_all=pool["_ret"].values
    dates_all=pool["_date"].values; stocks_all=pool["_stock"].values; held_all=pool["_held"].values
    if y_all.sum()<40 or (1-y_all).sum()<40: raise ValueError("Too few winners or losers in the pooled sample.")
    unique_dates=np.unique(dates_all); hidx=int(np.floor(len(unique_dates)*(1.0-cfg.holdout_fraction)))
    if hidx<=30 or hidx>=len(unique_dates)-10: raise ValueError("Not enough unique trading dates for development and final holdout.")
    hstart=unique_dates[hidx]
    hold_mask=dates_all>=hstart
    # Purge the final horizon matured signal rows separately for every stock.
    # This is safer than a fixed calendar-day gap when listings have missing sessions.
    dev_mask=np.zeros(len(dates_all),dtype=bool)
    for stock_name in np.unique(stocks_all):
        stock_rows=np.flatnonzero(stocks_all==stock_name)  # sorted by date in pool
        split_pos=int(np.searchsorted(dates_all[stock_rows],hstart,side="left"))
        safe_rows=max(0,split_pos-cfg.horizon)
        dev_mask[stock_rows[:safe_rows]]=True
    didx,hrow=np.where(dev_mask)[0],np.where(hold_mask)[0]
    X_dev,y_dev=X_all[didx],y_all[didx]; ret_dev,dates_dev,stocks_dev=ret_all[didx],dates_all[didx],stocks_all[didx]
    X_hold,y_hold,ret_hold=X_all[hrow],y_all[hrow],ret_all[hrow]
    folds=_date_folds(dates_dev,cfg)
    if not folds: raise ValueError("Not enough development history for date-based walk-forward folds.")
    names=sorted(live_rows)
    nind=len(names)*max(1,int(pool.groupby("_stock").size().median())//cfg.horizon)
    notes.append(f"{len(names)} stocks, {len(y_all):,} labelled rows, {len(feat)} features; roughly {nind} non-overlapping episodes.")
    notes.append(f"Final calendar-date holdout: {pd.Timestamp(hstart).date()} onward ({len(hrow):,} pooled rows); model selection uses development dates only.")
    notes.append("Stocks that move together are not independent observations.")
    if len(names)<5: notes.append("Fewer than 5 stocks: pooling helps little. Aim for 10+ liquid stocks and 3+ years.")
    oof={m:np.full(len(y_dev),np.nan) for m in MODEL_NAMES}; total=len(folds)*len(MODEL_NAMES)+len(MODEL_NAMES); done=0
    for f,(tr,te) in enumerate(folds,1):
        for m in MODEL_NAMES:
            say(0.12+0.55*done/total,f"Fold {f}/{len(folds)} - calibrated {m}")
            if len(np.unique(y_dev[tr]))<2: oof[m][te]=float(y_dev[tr][0])
            else:
                p,_,_=temporal_calibrated_predict(lambda m=m:make_model(m,cfg),X_dev[tr],y_dev[tr],X_dev[te],
                                                   calibration_fraction=cfg.calibration_fraction)
                oof[m][te]=p
            done+=1
    teall=np.concatenate([te for _,te in folds]); ycv,rcv=y_dev[teall],ret_dev[teall]
    base=trade_stats(rcv); rows=[]
    for m in MODEL_NAMES:
        p=oof[m][teall]; auc=roc_auc_score(ycv,p) if len(np.unique(ycv))>1 else np.nan; st=trade_stats(rcv[p>=cfg.threshold])
        rows.append({"Model":m,"AUC":auc,"AUC ±SE":auc_se(auc,int(ycv.sum()),int((1-ycv).sum())),
            "Log-loss":log_loss(ycv,np.clip(p,1e-6,1-1e-6),labels=[0,1]),"Brier":brier_score_loss(ycv,p),
            "Trades taken":st["n"],"Win rate":st["win_rate"],"Avg net return/trade":st["avg"],"Profit factor":st["profit_factor"]})
    table=pd.DataFrame(rows).set_index("Model"); best=table.sort_values(["AUC","Log-loss"],ascending=[False,True]).index[0]
    pmean_cv=np.mean([oof[m][teall] for m in MODEL_NAMES],axis=0)
    take_cv=(oof[best][teall]>=cfg.threshold)&(pmean_cv>=cfg.threshold)
    strategy_stats=trade_stats(rcv[take_cv])

    hp={}; hrows=[]
    for m in MODEL_NAMES:
        say(0.69+0.08*len(hp)/len(MODEL_NAMES),f"Holdout - {m}")
        p,_,_=temporal_calibrated_predict(lambda m=m:make_model(m,cfg),X_dev,y_dev,X_hold,
                                           calibration_fraction=cfg.calibration_fraction)
        hp[m]=p; auc=roc_auc_score(y_hold,p) if len(np.unique(y_hold))>1 else np.nan
        hrows.append({"Model":m,"AUC":auc,"Log-loss":log_loss(y_hold,np.clip(p,1e-6,1-1e-6),labels=[0,1]),
                      "Brier":brier_score_loss(y_hold,p)})
    hold_table=pd.DataFrame(hrows).set_index("Model"); pmean_h=np.mean(list(hp.values()),axis=0)
    take_h=(hp[best]>=cfg.threshold)&(pmean_h>=cfg.threshold)
    holdout_summary={"start":pd.Timestamp(dates_all[hrow].min()).date().isoformat(),
        "end":pd.Timestamp(dates_all[hrow].max()).date().isoformat(),"samples":int(len(hrow)),
        "best_model":best,"best_auc":float(hold_table.loc[best,"AUC"]),
        "ensemble_brier":float(brier_score_loss(y_hold,pmean_h)),
        "ensemble_log_loss":float(log_loss(y_hold,np.clip(pmean_h,1e-6,1-1e-6),labels=[0,1])),
        "take_stats":trade_stats(ret_hold[take_h]),"baseline":trade_stats(ret_hold),
        "threshold":float(cfg.threshold),"model_table":hold_table,
        "strategy_gate":"best-model probability AND ensemble-mean probability"}

    names=sorted(live_rows); X_live=pd.concat([live_rows[n][feat] for n in names]).values
    live={}; fitted={}; nn_loss=np.array([])
    for i,m in enumerate(MODEL_NAMES):
        say(0.80+0.16*i/len(MODEL_NAMES),f"Final live fit - {m}")
        p,mdl,_=temporal_calibrated_predict(lambda m=m:make_model(m,cfg),X_all,y_all,X_live,
                                             calibration_fraction=cfg.calibration_fraction)
        fitted[m]=mdl; live[m]=p
        if m.startswith("Neural"): nn_loss=mdl.loss_history_
    live_df=pd.DataFrame(live,index=names)

    null=None
    if cfg.null_perms>0:
        say(0.92,"Significance test (labels shifted within each stock)...")
        ref=best if not best.startswith("Neural") else "Logistic Regression"
        null=shift_null_test(X_dev,y_dev,folds,ref,cfg,cfg.null_perms,groups=stocks_dev)
    sig_rows=[]
    for n in names:
        v=decide(cfg,live_df.loc[n].to_dict(),table,best,base,null,strategy_stats=strategy_stats)
        sig_rows.append({"Stock":n,"Last close":last_close[n],"Signal":v["action"],
            f"P(win) {best.split(' (')[0]}":v["p_best"],"Ensemble mean":v["p_mean"],
            "Models >= thr":f"{v['votes']}/{v['n_models']}"})
    signals=pd.DataFrame(sig_rows).set_index("Stock")
    pbest=oof[best]; pmean=np.mean([oof[m] for m in MODEL_NAMES],axis=0)
    stock_rows=[]
    for n in names:
        msk=np.isin(np.arange(len(y_dev)),teall)&(stocks_dev==n)
        if msk.sum()<10: continue
        tk=msk&(pbest>=cfg.threshold)&(pmean>=cfg.threshold); st=trade_stats(ret_dev[tk])
        stock_rows.append({"Stock":n,"OOF samples":int(msk.sum()),
            "AUC":roc_auc_score(y_dev[msk],pbest[msk]) if len(np.unique(y_dev[msk]))>1 else np.nan,
            "Trades taken":st["n"],"Win rate":st["win_rate"],"Avg net return/trade":st["avg"]})
    stock_table=pd.DataFrame(stock_rows).set_index("Stock") if stock_rows else pd.DataFrame()
    take_mask=np.isin(np.arange(len(y_dev)),teall)&(pbest>=cfg.threshold)&(pmean>=cfg.threshold)
    trades=pd.DataFrame({"date":dates_dev[take_mask],"stock":stocks_dev[take_mask],
        "p_win":pbest[take_mask],"p_mean":pmean[take_mask],"ret":ret_dev[take_mask],
        "bars_held":held_all[didx][take_mask]}).sort_values("date").reset_index(drop=True)
    imp=pd.concat([pd.Series(fitted[m].feature_importances_,feat) for m in ("Random Forest","Gradient Boosting")],axis=1).mean(axis=1)
    imp=(imp/imp.sum()).sort_values(ascending=False); gi=imp.groupby(lambda c:groups.get(c,"Other")).sum().sort_values(ascending=False)
    say(0.97,"Hypothesis tests...")
    tests=I.suite(pd.DataFrame(X_dev,columns=feat),y_dev,ret_dev,dates_dev,oof,folds,best,cfg.threshold,
                  cfg.horizon,groups=stocks_dev,groups_map=groups,seed=cfg.seed)
    say(1.0,"Done")
    return MultiResult(cfg,names,len(y_all),table,best,live_df,signals,stock_table,trades,base,null,
                       imp,gi,nn_loss,notes,tests,holdout_summary)

def capacity_filter(trades: pd.DataFrame, max_positions: int = 5,
                    trading_dates: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Filter overlapping trades, using an exchange-session calendar when supplied.

    bars_held counts from the signal date through the exit trading bar. Weekday
    arithmetic is a fallback only; it cannot represent exchange holidays.
    """
    if trades.empty:
        return trades
    t = trades.sort_values(["date", "p_win"], ascending=[True, False]).reset_index(drop=True)
    d0 = t["date"].values.astype("datetime64[D]")
    if trading_dates is not None and len(trading_dates):
        calendar=np.unique(np.asarray(trading_dates,dtype="datetime64[D]"))
        indices=np.searchsorted(calendar,d0,side="left")
        exit_indices=indices+t["bars_held"].values.astype(int)
        exits=np.full(len(t),np.datetime64("2262-04-11"),dtype="datetime64[D]")
        valid_exit=exit_indices<len(calendar)
        exits[valid_exit]=calendar[exit_indices[valid_exit]]
    else:
        exits=np.busday_offset(d0,t["bars_held"].values.astype(int),roll="forward")
    keep, open_pos = [], []                      # open_pos: (exit_date, stock)
    for i in range(len(t)):
        open_pos = [(x, s_) for x, s_ in open_pos if x > d0[i]]
        if len(open_pos) < max_positions and all(s_ != t["stock"].iat[i] for _, s_ in open_pos):
            keep.append(i); open_pos.append((exits[i], t["stock"].iat[i]))
    return t.iloc[keep].reset_index(drop=True)


def monte_carlo(rets, alloc: float = 0.10, n_sims: int = 5000, block: int = 5, n_trades: Optional[int] = None,
                ruin_dd: float = 0.30, seed: int = 0) -> dict:
    """Moving-block bootstrap of chronological trade returns -> distribution of equity paths.
    Each trade risks `alloc` of current equity (equity *= 1 + alloc*ret), trades taken one after another
    (ignores overlap, so it is an approximation).  Blocks keep losing streaks / clustering realistic.
    It can only re-arrange the trades it is given: it cannot create information that is not in them."""
    r = np.asarray(rets, float)
    if len(r) < 8:
        raise ValueError("Need at least 8 trades for a Monte Carlo.")
    n = int(n_trades or len(r)); block = max(1, min(block, len(r)))
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, len(r) - block + 1, (n_sims, nb))
    R = r[(starts[:, :, None] + np.arange(block)).reshape(n_sims, -1)[:, :n]]
    eq = np.concatenate([np.ones((n_sims, 1)), np.cumprod(1 + alloc * R, axis=1)], axis=1)
    dd = 1 - eq / np.maximum.accumulate(eq, axis=1)
    streak = np.zeros(n_sims); cur = np.zeros(n_sims)
    for j in range(n):
        cur = (cur + 1) * (R[:, j] <= 0); streak = np.maximum(streak, cur)
    q = lambda a, qs=(5, 25, 50, 75, 95): dict(zip(qs, np.percentile(a, qs)))
    final = eq[:, -1] - 1
    return dict(n_trades=n, n_input=len(r), alloc=alloc, block=block, n_sims=n_sims,
                input=trade_stats(r), final=q(final), p_loss=float((final < 0).mean()),
                maxdd=q(dd.max(axis=1)), p_ruin=float((dd.max(axis=1) >= ruin_dd).mean()), ruin_dd=ruin_dd,
                streak=q(streak), fan={k: np.percentile(eq, k, axis=0) for k in (5, 25, 50, 75, 95)},
                max_dd_all=dd.max(axis=1), final_all=final)


if __name__ == "__main__":
    import argparse, sys
    ap = argparse.ArgumentParser(description="Train + report on an OHLCV csv")
    ap.add_argument("daily_csv"); ap.add_argument("--h1"); ap.add_argument("--m30")
    ap.add_argument("--direction", default="long"); ap.add_argument("--tp", type=float, default=0.10)
    ap.add_argument("--sl", type=float, default=0.10); ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=10000); ap.add_argument("--threshold", type=float, default=0.55)
    a = ap.parse_args()
    df, ld_notes = load_ohlcv(a.daily_csv)
    for n in ld_notes:
        print("load note:", n, file=sys.stderr)
    intr = {}
    if a.h1: intr["h1"] = load_ohlcv(a.h1)[0]
    if a.m30: intr["m30"] = load_ohlcv(a.m30)[0]
    cfg = Config(direction=a.direction, tp=a.tp, sl=a.sl, horizon=a.horizon, epochs=a.epochs, threshold=a.threshold)
    r = run_pipeline(df, intr, cfg, progress=lambda f, m: print(f"[{f:4.0%}] {m}", file=sys.stderr))
    print(format_text_report(r))
