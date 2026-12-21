"""
quant.py - Strategy 3: probability / pricing theory
===================================================
Combines
  * lognormal price model, z-values, P(close above / below / between prices)
  * statistical tests of the return distribution (skew, kurtosis, Jarque-Bera, drift t-test)
  * a Markov chain on daily return states (transition matrix, stationary law, chi-square memory test)
  * barrier probabilities  P(+TP before -SL within T days)  from three engines
        (lognormal/GBM, Markov-bootstrap, historical frequency)
  * contingent claims: a capped target/stop trade is a *collar* payoff; replicating portfolio
    (Delta shares + bond B) on a binomial tree, risk-neutral probability, Black-Scholes check
into a take / skip rule that is back-tested day by day with NO look-ahead.

Conventions
-----------
m = mean DAILY LOG return, s = std of DAILY LOG returns.  ln(S_T/S_0) ~ N(m*T, s^2*T)  (T in days here).
Arithmetic drift per year  mu = 252*m + sigma^2/2   (sigma = s*sqrt(252)).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

import engine as E

N = stats.norm


# =============================================================================
# 1. DISTRIBUTION OF RETURNS, LOGNORMAL PRICES, Z-VALUES
# =============================================================================

def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff().dropna()


def return_stats(lr) -> dict:
    """Moments, normality test and a t-test of 'is the drift really different from zero?'"""
    lr = np.asarray(lr, float)
    n, m, s = len(lr), lr.mean(), lr.std(ddof=1)
    se = s / np.sqrt(n)
    t = m / se
    jb = stats.jarque_bera(lr)
    return dict(n=n, m=m, s=s, mu_ann=m * 252, sigma_ann=s * np.sqrt(252), se_mu_ann=se * 252,
                skew=float(stats.skew(lr)), excess_kurtosis=float(stats.kurtosis(lr)),
                jb_stat=float(jb.statistic), jb_p=float(jb.pvalue), drift_t=float(t),
                drift_p=float(2 * (1 - N.cdf(abs(t)))))




def fit_garch11(r, horizon: int = 30) -> dict:
    """Fit Gaussian GARCH(1,1) by constrained quasi-MLE and forecast daily variance.

    A documented EWMA fallback is used if the optimizer cannot produce a stable fit.
    """
    x=np.asarray(r,dtype=float); x=x[np.isfinite(x)]
    if len(x)<40: raise ValueError("GARCH(1,1) needs at least 40 finite daily returns.")
    if horizon<1: raise ValueError("horizon must be positive")
    sample_var=max(float(np.var(x,ddof=1)),1e-10); sample_mean=float(np.mean(x)); sd=float(np.sqrt(sample_var))
    def variance_path(params):
        mu,omega,alpha,beta=params; resid=x-mu; h=np.empty(len(x)); h[0]=sample_var
        for i in range(1,len(x)): h[i]=omega+alpha*resid[i-1]**2+beta*h[i-1]
        return resid,h
    def objective(params):
        mu,omega,alpha,beta=params
        if omega<=0 or alpha<0 or beta<0 or alpha+beta>=0.999: return 1e50
        resid,h=variance_path(params)
        if not np.isfinite(h).all() or np.any(h<=0): return 1e50
        return float(0.5*np.sum(np.log(h)+resid**2/h))
    initial=np.array([sample_mean,sample_var*0.05,0.05,0.90])
    result=minimize(objective,initial,method="SLSQP",
        bounds=[(sample_mean-3*sd,sample_mean+3*sd),(sample_var*1e-8,sample_var*5.0),(1e-6,0.40),(1e-6,0.998)],
        constraints=[{"type":"ineq","fun":lambda p:0.998-p[2]-p[3]}],
        options={"maxiter":500,"ftol":1e-9})
    fitted=bool(result.success and np.isfinite(result.fun) and np.isfinite(result.x).all()
        and result.x[1]>0 and result.x[2]>=0 and result.x[3]>=0 and result.x[2]+result.x[3]<0.999)
    if fitted:
        mu,omega,alpha,beta=map(float,result.x); resid,h=variance_path(result.x)
        forecast=np.empty(horizon); forecast[0]=omega+alpha*resid[-1]**2+beta*h[-1]
        for j in range(1,horizon): forecast[j]=omega+(alpha+beta)*forecast[j-1]
        method="GARCH(1,1)"
    else:
        lam=0.94; current=sample_var
        for value in x: current=lam*current+(1-lam)*(value-sample_mean)**2
        forecast=np.full(horizon,max(current,1e-10)); mu,omega,alpha,beta=sample_mean,np.nan,1-lam,lam
        method="EWMA fallback"
    forecast=np.maximum(forecast,1e-10); sigma_path=np.sqrt(forecast)
    return {"method":method,"fitted":fitted,"mu":float(mu),"omega":float(omega) if np.isfinite(omega) else np.nan,
        "alpha":float(alpha),"beta":float(beta),"persistence":float(alpha+beta),
        "sigma_path":sigma_path,"variance_path":forecast,"avg_sigma":float(np.sqrt(forecast.mean())),
        "last_sigma":float(sigma_path[0])}


def z_to_price(S0: float, K: float, T: float, m: float, s: float) -> float:
    """z-value of price K at horizon T (days):  z = (ln(K/S0) - m*T) / (s*sqrt(T))."""
    return (np.log(K / S0) - m * T) / (s * np.sqrt(T))


def prob_close_above(S0, K, T, m, s) -> dict:
    z = z_to_price(S0, K, T, m, s)
    return dict(z=float(z), p_below=float(N.cdf(z)), p_above=float(1 - N.cdf(z)))


def prob_close_between(S0, lo, hi, T, m, s) -> float:
    return float(N.cdf(z_to_price(S0, hi, T, m, s)) - N.cdf(z_to_price(S0, lo, T, m, s)))


def lognormal_quantiles(S0, T, m, s, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> Dict[float, float]:
    return {q: float(S0 * np.exp(m * T + s * np.sqrt(T) * N.ppf(q))) for q in qs}


# =============================================================================
# 2. BARRIER PROBABILITIES
# =============================================================================

def barrier_closed_form(up: float, dn: float, nu: float, s: float) -> float:
    """P(log-price hits +up before -dn), infinite horizon, drift nu per day, vol s per day.
    Scale function of Brownian motion with drift: s(x) = exp(-2*nu*x/s^2)."""
    if abs(nu) < 1e-12:
        return dn / (up + dn)
    k = 2 * nu / s ** 2
    return float((1 - np.exp(k * dn)) / (np.exp(-k * up) - np.exp(k * dn)))


class DrawBank:
    """Pre-drawn random numbers, re-used for every day (common random numbers => stable comparisons)."""
    def __init__(self, n_paths: int, T: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n, self.T = n_paths, T
        self.Z = rng.standard_normal((n_paths, T))
        self.U1, self.U2 = rng.random((n_paths, T)), rng.random((n_paths, T))
        self.V, self.W = rng.random((n_paths, T)), rng.random((n_paths, T))


def _to_logpaths(inc: np.ndarray) -> np.ndarray:
    return np.concatenate([np.zeros((inc.shape[0], 1)), np.cumsum(inc, axis=1)], axis=1)


def gbm_logpaths(m: float, s, bank: DrawBank) -> np.ndarray:
    sigma=np.asarray(s,dtype=float)
    if sigma.ndim==0: increments=m+float(sigma)*bank.Z
    else:
        if sigma.shape!=(bank.T,): raise ValueError(f"sigma path must have shape ({bank.T},)")
        increments=m+bank.Z*sigma.reshape(1,-1)
    return _to_logpaths(increments)


def trade_from_paths(X: np.ndarray, s: float, bank: DrawBank, tp: float, sl: float, cost: float,
                     direction: str = "long", bridge: bool = True) -> dict:
    """Outcome of the target/stop/time-out trade on simulated log-paths X (n x T+1).
    A Brownian-bridge step adds the chance that the path crossed a barrier *inside* a day (like a high/low)."""
    long = direction == "long"
    up = np.log(1 + tp) if long else np.log(1 + sl)
    dn = -np.log(1 - sl) if long else -np.log(1 - tp)
    x0, x1 = X[:, :-1], X[:, 1:]
    n, T = x0.shape
    sigma=np.asarray(s,dtype=float)
    if sigma.ndim==0: variance=float(sigma)**2
    else:
        if sigma.shape!=(T,): raise ValueError(f"sigma path must have shape ({T},)")
        variance=sigma.reshape(1,-1)**2
    if bridge and np.all(np.asarray(variance)>0):
        p_up=np.where((x0<up)&(x1<up),np.exp(-2*(up-x0)*(up-x1)/variance),0.0)
        p_dn=np.where((x0>-dn)&(x1>-dn),np.exp(-2*(x0+dn)*(x1+dn)/variance),0.0)
        hit_up = (x1 >= up) | (bank.U1 < p_up)
        hit_dn = (x1 <= -dn) | (bank.U2 < p_dn)
    else:
        hit_up, hit_dn = x1 >= up, x1 <= -dn
    anyh = hit_up | hit_dn
    has = anyh.any(axis=1)
    first = np.where(has, anyh.argmax(axis=1), T - 1)
    rows = np.arange(n)
    up_at, dn_at = hit_up[rows, first] & has, hit_dn[rows, first] & has
    if long:   # stop (down) wins ties - same conservative rule as the labels
        tp_hit, sl_hit = up_at & ~dn_at, dn_at
    else:      # stop (up) wins ties
        tp_hit, sl_hit = dn_at & ~up_at, up_at
    ST = np.exp(X[:, -1])
    term = (ST - 1) if long else (1 - ST)
    ret = np.where(tp_hit, tp, np.where(sl_hit, -sl, term)) - cost
    to = ~(tp_hit | sl_hit)
    return dict(p_tp=float(tp_hit.mean()), p_sl=float(sl_hit.mean()), p_to=float(to.mean()),
                p_win=float((ret > 0).mean()), ev=float(ret.mean()),
                bars=float(np.where(to, T, first + 1).mean()))


# =============================================================================
# 3. MARKOV CHAIN ON DAILY RETURN STATES
# =============================================================================

STATE_NAMES = {3: ["Down", "Flat", "Up"], 5: ["Big down", "Down", "Flat", "Up", "Big up"]}
_THR = {3: [-0.5, 0.5], 5: [-1.5, -0.5, 0.5, 1.5]}


@dataclass
class MarkovModel:
    k: int
    thr: np.ndarray
    counts: np.ndarray
    P: np.ndarray
    pi: np.ndarray
    state_rets: List[np.ndarray]
    chi2_p: float
    mean_all: float
    last_state: int


def stationary(P: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(P.T)
    vec = np.real(v[:, np.argmin(np.abs(w - 1))])
    return vec / vec.sum()


def fit_markov(r, k: int = 3, alpha: float = 1.0) -> MarkovModel:
    """States from standardised daily log returns; P_ij = P(next state j | today i) with Laplace smoothing."""
    r = np.asarray(r, float)
    mu, sd = r.mean(), r.std()
    thr = mu + np.array(_THR[k]) * sd
    st = np.digitize(r, thr)
    counts = np.zeros((k, k))
    for a, b in zip(st[:-1], st[1:]):
        counts[a, b] += 1
    P = (counts + alpha) / (counts + alpha).sum(axis=1, keepdims=True)
    chi = np.nan
    if (counts.sum(0) > 0).all() and (counts.sum(1) > 0).all():
        chi = float(stats.chi2_contingency(counts)[1])     # H0: next state independent of today's state
    rets = [r[st == i] if (st == i).sum() >= 3 else r for i in range(k)]
    return MarkovModel(k, thr, counts, P, stationary(P), rets, chi, float(mu), int(st[-1]))


def n_step(model: MarkovModel, state: int, n: int) -> np.ndarray:
    return np.linalg.matrix_power(model.P, n)[state]


def markov_logpaths(model: MarkovModel, start_state: int, bank: DrawBank, m_target: Optional[float] = None) -> np.ndarray:
    """Simulate: next state ~ P[state]; return ~ bootstrap from that state's own history."""
    n, T = bank.Z.shape
    cum = np.cumsum(model.P, axis=1)
    st = np.full(n, start_state)
    inc = np.empty((n, T))
    for j in range(T):
        st = np.minimum((bank.V[:, j, None] > cum[st]).sum(axis=1), model.k - 1)
        for i in range(model.k):
            mk = st == i
            if mk.any():
                arr = model.state_rets[i]
                inc[mk, j] = arr[np.minimum((bank.W[mk, j] * len(arr)).astype(int), len(arr) - 1)]
    if m_target is not None:                       # keep the state-to-state differences, but use the same overall drift as the lognormal engine
        inc += m_target - model.mean_all
    return _to_logpaths(inc)


# =============================================================================
# 4. CONTINGENT CLAIMS, REPLICATING PORTFOLIO, RISK-NEUTRAL vs REAL-WORLD
# =============================================================================

def lognormal_expected_call(S0, K, T, mu, sigma) -> float:
    """E[(S_T - K)^+] when S grows at arithmetic rate mu (T in YEARS). With mu=r and a discount factor = Black-Scholes."""
    d1 = (np.log(S0 / K) + (mu + sigma ** 2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(S0 * np.exp(mu * T) * N.cdf(d1) - K * N.cdf(d2))


def lognormal_expected_put(S0, K, T, mu, sigma) -> float:
    return lognormal_expected_call(S0, K, T, mu, sigma) - S0 * np.exp(mu * T) + K


def bs_price(S0, K, T, r, sigma, kind="call") -> float:
    c = np.exp(-r * T) * lognormal_expected_call(S0, K, T, r, sigma)
    return c if kind == "call" else c - S0 + K * np.exp(-r * T)


def rn_prob_above(S0, K, T, r, sigma) -> float:
    """Risk-neutral P(S_T > K) = N(d2) with drift r; replace r by mu for the real-world version."""
    return float(N.cdf((np.log(S0 / K) + (r - sigma ** 2 / 2) * T) / (sigma * np.sqrt(T))))


def binomial_replication(S0: float, payoff: Callable[[np.ndarray], np.ndarray], T: float, r: float,
                         sigma: float, n: int = 3) -> dict:
    """Cox-Ross-Rubinstein tree. At every node a portfolio of  Delta shares + B in bonds replicates the claim:
         Delta = (Vu - Vd)/(S*u - S*d),   B = (Vu - Delta*S*u)/R,   V = Delta*S + B = (q*Vu + (1-q)*Vd)/R."""
    dt = T / n
    u = np.exp(sigma * np.sqrt(dt)); d = 1 / u; R = np.exp(r * dt)
    q = (R - d) / (u - d)
    S = [S0 * u ** np.arange(i, -1, -1) * d ** np.arange(0, i + 1) for i in range(n + 1)]   # j-th entry: i-j ups... ordered high->low
    V = [None] * (n + 1); V[n] = np.asarray(payoff(S[n]), float)
    D = [None] * n; B = [None] * n
    for i in range(n - 1, -1, -1):
        Vu, Vd = V[i + 1][:-1], V[i + 1][1:]
        Su, Sd = S[i] * u, S[i] * d
        D[i] = (Vu - Vd) / (Su - Sd)
        B[i] = (Vu - D[i] * Su) / R
        V[i] = D[i] * S[i] + B[i]
    return dict(price=float(V[0][0]), delta=float(D[0][0]), bond=float(B[0][0]), q=float(q), u=float(u), d=float(d),
                R=float(R), S=S, V=V, D=D, B=B)


def collar_view(S0, tp, sl, T_years, mu, sigma, r) -> dict:
    """A long trade held to the horizon with +tp cap and -sl floor pays  clip(S_T - S0, -sl*S0, tp*S0)
    = (S_T - S0) + Put(K=S0(1-sl)) - Call(K=S0(1+tp))   i.e. a COLLAR.
    Real-world expectation (drift mu) vs risk-neutral fair value (drift r): the gap is the 'view' on drift."""
    L, H = S0 * (1 - sl), S0 * (1 + tp)

    def expected(drift):
        return S0 * np.exp(drift * T_years) - S0 + lognormal_expected_put(S0, L, T_years, drift, sigma) \
            - lognormal_expected_call(S0, H, T_years, drift, sigma)

    e_p, e_q = expected(mu), expected(r)
    return dict(E_real=e_p / S0, E_rn_forward=e_q / S0, PV_fair=np.exp(-r * T_years) * e_q / S0,
                put=bs_price(S0, L, T_years, r, sigma, "put") / S0, call=bs_price(S0, H, T_years, r, sigma, "call") / S0,
                payoff=lambda S: np.clip(S - S0, -sl * S0, tp * S0))


# =============================================================================
# 5. THE STRATEGY
# =============================================================================

@dataclass
class QConfig:
    direction: str = "long"
    tp: float = 0.10
    sl: float = 0.10
    horizon: int = 30
    cost: float = 0.002
    window: int = 120          # trailing bars for volatility and the Markov chain
    drift_window: int = 60     # shorter window for the drift (drift needs to react faster than volatility)
    drift_shrink: float = 1.0  # multiplier on the drift that survives the t-test gate
    t_gate: float = 2.0        # use the estimated drift only if |t| >= t_gate, else assume ZERO drift (0 = always use it)
    markov_k: int = 3
    n_paths: int = 1500
    max_z: float = 1.5         # skip if the target is further than this many std-devs away
    min_ev: float = 0.0        # an engine votes "take" if its excess expected return (lognormal, Markov) or recent realised return (historical) > min_ev
    vote_mode: str = "p_target"  # "p_target": engine says YES if P(target hit first) >= min_p_target ; "excess_ev": YES if excess expected return > min_ev
    min_p_target: float = 0.35   # used when vote_mode == "p_target"
    min_votes: int = 2         # engines that must agree
    use_hist: bool = True      # include the slow "historical frequency" engine in the vote
    seed: int = 0


def analyze(r, cfg: QConfig, bank: DrawBank) -> dict:
    """Everything the strategy knows at the close of a day, from the trailing log returns r."""
    r = np.asarray(r, float)
    rs = return_stats(r)
    s = rs["s"]
    rd = r[-cfg.drift_window:]
    m_hat = float(rd.mean())
    drift_sd=float(np.std(rd,ddof=1)) if len(rd)>1 else s
    rs["drift_t"]=m_hat/max(drift_sd/np.sqrt(len(rd)),1e-12)  # use the drift-window standard error
    rs["m_drift"] = m_hat
    significant = abs(rs["drift_t"]) >= cfg.t_gate
    m_used = cfg.drift_shrink * m_hat if significant else 0.0
    rs["drift_significant"] = bool(significant)
    garch=fit_garch11(r,cfg.horizon)
    sigma_path=garch["sigma_path"]
    gbm=trade_from_paths(gbm_logpaths(m_used,sigma_path,bank),sigma_path,bank,cfg.tp,cfg.sl,cfg.cost,cfg.direction)
    mk = fit_markov(r, cfg.markov_k)
    mkv = trade_from_paths(markov_logpaths(mk, mk.last_state, bank, m_used), s, bank, cfg.tp, cfg.sl, cfg.cost, cfg.direction)
    # neutral benchmark = same engines, same random numbers, ZERO drift.  An engine only gets credit for the
    # EXCESS expected return that its drift view adds (convexity / cost / barrier asymmetry are not an edge).
    gbm0=trade_from_paths(gbm_logpaths(0.0,sigma_path,bank),sigma_path,bank,cfg.tp,cfg.sl,cfg.cost,cfg.direction)
    mkv0 = trade_from_paths(markov_logpaths(mk, mk.last_state, bank, 0.0), s, bank, cfg.tp, cfg.sl, cfg.cost, cfg.direction)
    tgt = np.log(1 + cfg.tp) if cfg.direction == "long" else -np.log(1 - cfg.tp)
    s_forecast=garch["avg_sigma"]
    z_req=(tgt-m_used*cfg.horizon)/(s_forecast*np.sqrt(cfg.horizon)) if cfg.direction=="long" else \
        (-np.log(1-cfg.tp)+m_used*cfg.horizon)/(s_forecast*np.sqrt(cfg.horizon))
    return dict(stats=rs,m_used=m_used,s=s,s_garch=s_forecast,garch=garch,gbm=gbm,markov=mkv,gbm0=gbm0,
                markov0=mkv0,model=mk,z_req=float(z_req),excess_ln=gbm["ev"]-gbm0["ev"],
                excess_mk=mkv["ev"]-mkv0["ev"])


def engine_values(x, cfg: QConfig) -> Dict[str, float]:
    """The number each engine votes with (x: a back-test row or dict)."""
    if cfg.vote_mode == "p_target":
        v = {"lognormal": x["p_tp_ln"], "markov": x["p_tp_mk"]}
        if cfg.use_hist:
            v["historical"] = x["p_hist"]
    else:
        v = {"lognormal": x["ev_lognormal"], "markov": x["ev_markov"]}
        if cfg.use_hist:
            v["historical"] = x["ev_hist"]
    return v


def decide(vals_in: Dict[str, float], z_req: float, cfg: QConfig, drift_t: float = np.nan) -> dict:
    """Vote -> action.  p_target mode: an engine says YES when its P(target hit before stop) >= min_p_target.
    excess_ev mode: YES when its expected return above the zero-drift benchmark is > min_ev."""
    vals = {k: v for k, v in vals_in.items() if v == v}
    thr = cfg.min_p_target if cfg.vote_mode == "p_target" else cfg.min_ev
    votes = sum((v >= thr) if cfg.vote_mode == "p_target" else (v > thr) for v in vals.values())
    score = float(np.mean(list(vals.values()))) if vals else np.nan
    reachable = z_req <= cfg.max_z
    enough = votes >= cfg.min_votes and (cfg.vote_mode == "p_target" or score > cfg.min_ev)
    take = bool(enough and reachable)
    what = "P(target) >= %.0f%%" % (100 * cfg.min_p_target) if cfg.vote_mode == "p_target" else "a positive excess expected return"
    if not take:
        action = "SKIP"
        why = ("target too far for this volatility (z=%.2f > %.2f)" % (z_req, cfg.max_z)) if (enough and not reachable) else \
              "fewer than %d of %d engines show %s" % (cfg.min_votes, len(vals_in), what)
    elif drift_t == drift_t and abs(drift_t) < 2 and cfg.vote_mode != "p_target":
        action, why = "TAKE (LOW CONFIDENCE)", "engines agree, but the drift is not statistically different from zero (|t|<2)"
    else:
        action, why = "TAKE", "enough engines show " + what
    return dict(action=action, reason=why, votes=int(votes), n_engines=len(vals), mean_ev=score)


def rolling_backtest(daily: pd.DataFrame, cfg: QConfig, bank: Optional[DrawBank] = None,
                     progress: Optional[Callable[[float, str], None]] = None) -> pd.DataFrame:
    """Day-by-day: use ONLY the trailing `window` returns + labels that were already resolved, decide,
    then attach what actually happened (same triple-barrier trade as the ML strategies)."""
    ecfg = E.Config(direction=cfg.direction, tp=cfg.tp, sl=cfg.sl, horizon=cfg.horizon, cost=cfg.cost)
    lab = E.triple_barrier(daily, ecfg)
    close = daily.close.values
    lr = np.diff(np.log(close))               # lr[i] = return into bar i+1
    n, W, hz = len(daily), cfg.window, cfg.horizon
    bank = bank or DrawBank(cfg.n_paths, hz, cfg.seed)
    ret = lab.ret.values
    outc = lab.outcome.values
    rows = []
    for t in range(W, n):
        if progress and t % 25 == 0:
            progress((t - W) / max(n - W, 1), f"day {t - W}/{n - W}")
        a = analyze(lr[t - W:t], cfg, bank)
        past = ret[max(0, t - hz - W):max(0, t - hz)]            # entries already resolved by t
        past = past[~np.isnan(past)]
        ev_emp = float(past.mean()) if len(past) >= 10 else np.nan
        past_out = outc[max(0, t - hz - W):max(0, t - hz)]
        past_out = past_out[~np.isnan(past_out)]
        p_hist = float((past_out == 1).mean()) if len(past_out) >= 10 else np.nan   # share of recent comparable entries that hit the target
        ev = {"lognormal": a["excess_ln"], "markov": a["excess_mk"], "historical": ev_emp}
        vals = engine_values(dict(p_tp_ln=a["gbm"]["p_tp"], p_tp_mk=a["markov"]["p_tp"], p_hist=p_hist,
                                  ev_lognormal=ev["lognormal"], ev_markov=ev["markov"], ev_hist=ev_emp), cfg)
        d = decide(vals, a["z_req"], cfg, a["stats"]["drift_t"])
        rows.append(dict(date=daily.index[t], ev_lognormal=ev["lognormal"], ev_markov=ev["markov"], ev_hist=ev_emp, ev_ln_abs=a["gbm"]["ev"], ev_ln_neutral=a["gbm0"]["ev"],
                         p_tp_ln=a["gbm"]["p_tp"], p_tp_mk=a["markov"]["p_tp"], p_hist=p_hist, p_sl_ln=a["gbm"]["p_sl"], z_req=a["z_req"], drift_t=a["stats"]["drift_t"],
                         votes=d["votes"], score=d["mean_ev"], take=d["action"] != "SKIP", action=d["action"],
                         ret=lab.ret.iloc[t], y=lab.y.iloc[t], outcome=lab.outcome.iloc[t], bars_held=lab.bars_held.iloc[t]))
    return pd.DataFrame(rows).set_index("date")


def _auc(score, y):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, score) if len(np.unique(y)) > 1 else np.nan


def evaluate(bts: Dict[str, pd.DataFrame], cfg: QConfig, n_perm: int = 200, seed: int = 0) -> dict:
    """Pooled out-of-sample scorecard.  Ranking skill = mean of WITHIN-stock AUCs (so differences between
    stocks cannot masquerade as skill); significance = same statistic with each stock's labels circularly
    shifted in time (keeps clustering, breaks alignment)."""
    ok = {k: b[b.ret.notna() & b.score.notna()] for k, b in bts.items()}
    ok = {k: b for k, b in ok.items() if len(b)}
    allr = pd.concat([b.assign(stock=k) for k, b in ok.items()])
    base = E.trade_stats(allr.ret.values)
    taken = E.trade_stats(allr.ret[allr["take"]].values)

    def mean_auc(ys):
        v = [_auc(b.score.values, ys[k]) for k, b in ok.items()]
        v = [x for x in v if x == x]
        return float(np.mean(v)) if v else np.nan

    ys0 = {k: b.y.values.astype(int) for k, b in ok.items()}
    real = mean_auc(ys0)
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_perm):
        ys = {}
        for k, yk in ys0.items():
            lo, hi = cfg.horizon + 10, len(yk) - cfg.horizon - 10
            ys[k] = np.roll(yk, int(rng.integers(lo, hi))) if hi > lo else yk
        v = mean_auc(ys)
        if v == v:
            nulls.append(v)
    nulls = np.array(nulls)
    p = float((1 + (nulls >= real).sum()) / (1 + len(nulls))) if len(nulls) else np.nan
    return dict(baseline=base, taken=taken, auc=float(real), null_mean=float(nulls.mean()) if len(nulls) else np.nan,
                null_sd=float(nulls.std()) if len(nulls) else np.nan, p_value=p, n_perm=len(nulls), trades=allr[allr["take"]])


def to_trades(ev: dict) -> pd.DataFrame:
    """Shape the taken trades for engine.capacity_filter / engine.monte_carlo."""
    t = ev["trades"].reset_index().rename(columns={"index": "date"})
    t["p_win"] = t["score"]
    return t[["date", "stock", "p_win", "ret", "bars_held"]].sort_values("date").reset_index(drop=True)
