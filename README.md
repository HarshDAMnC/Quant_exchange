# Quant_exchange — Quantitative Trading Research Lab

A Python/Streamlit research project for studying trade classification, statistical forecasting, probability models, volatility, market regimes, derivative pricing, relative-value trading and portfolio risk using historical OHLCV data.

> **Research and paper-trading software only.** The project does not provide reliable price forecasts or establish a profitable trading edge. A model forecast or statistical test is an estimate under its sample and modelling assumptions, not a guarantee.

## What is included

### 1. Single-stock ML trade filter

Files: **app.py**, **engine.py**

- Loads NSE-style and TradingView OHLCV CSVs.
- Builds daily, completed-weekly and optional intraday features.
- Computes 20 candlestick patterns, candle geometry, SMA/EMA features, RSI, MACD, ATR, returns, volume, swing-pivot support/resistance and rolling price levels.
- Labels a trade from the next session's open using configurable target, stop, holding horizon and round-trip costs.
- Trains five classifiers: a NumPy neural network, Gradient Boosting, Random Forest, Extra Trees and Logistic Regression.
- Reports TAKE / SKIP probabilities, model comparisons, feature importance, statistical tests and a separate chronological holdout.

The neural network is implemented with NumPy: two tanh hidden layers, a sigmoid output, binary cross-entropy, backpropagation, momentum gradient descent and L2 regularization. Its gradients are checked against numerical finite differences.

### 2. Multi-stock pooled ML and portfolio risk

Files: **engine.py**, **pages/2_Multi_stock_and_Monte_Carlo.py**

- Pools comparable ratio-based features across stocks.
- Uses date-aligned walk-forward validation and a common chronological holdout.
- Produces per-stock live probabilities from shared models.
- Applies a position-capacity filter, using supplied trading-session dates for exit timing.
- Uses moving-block bootstrap simulations to explore equity paths, drawdowns and losing streaks.

The Monte Carlo output is conditional on the input trade returns. The current equity simulation compounds trades sequentially and is an approximation, not a full event-driven reconstruction of simultaneous positions, margin, financing or market impact.

### 3. Probability and derivatives research

Files: **quant.py**, **pages/3_Quant_Probability_Strategy.py**

- Log returns and lognormal price distributions.
- Geometric Brownian Motion path simulation.
- Target-before-stop barrier probabilities with a Brownian-bridge crossing approximation.
- Markov chains on discretized daily-return states, transition matrices and stationary distributions.
- GARCH(1,1) conditional volatility forecasts, with an EWMA fallback if constrained fitting fails.
- Risk-neutral probability, Black-Scholes, put-call parity, binomial-tree replication, delta and bond hedging.
- Day-by-day rolling backtests using only the trailing information available at each signal date.

The Markov simulation is an empirical state-transition/bootstrap model. The option-pricing section is a theoretical pricing and replication exercise; it is not a forecast of physical stock returns.

### 4. Box–Jenkins time-series forecasting and pairs trading

Files: **time_series.py**, **pairs_trading.py**, **pages/4_Time_Series_and_Pairs_Trading.py**

This page contains two independent decision engines. A directional forecast for one stock is not combined into a score with a relative-value pair trade.

**A. Time Series — Box–Jenkins ARIMA**

- Uses each completed session's open-to-close log return, ln(Close / Open), as the next-session forecast target. A signal after session t close forecasts session t+1 open-to-close return, with next-open entry and same-session close exit in the paper backtest.
- Performs Box–Jenkins identification using complementary ADF and KPSS stationarity tests. Uses d=0 when the return series passes both; otherwise checks the first difference and uses d=1 only when it passes both.
- Displays ACF/PACF on the stationary input to guide AR and MA order identification.
- Estimates a bounded candidate grid of ARIMA(p,d,q) models by maximum likelihood; compares AIC and BIC and prefers converged candidates with acceptably white residuals.
- Checks residual autocorrelation with Ljung–Box. Jarque–Bera is reported as an informational residual-shape diagnostic.
- Forecasts the next session's return with a 95% prediction interval.
- Returns BUY / SELL-SHORT only when stationarity and residual diagnostics pass, volatility is within the configured cap, and the whole prediction interval clears the estimated round-trip cost plus minimum edge. Otherwise it returns SKIP.
- Includes a chronological walk-forward forecast and compares MAE with a zero-return baseline, directional accuracy, net strategy return, Sharpe and drawdown.

**B. Pairs — correlation discovery and cointegration-based mean reversion**

- Upload multiple stock files; dates are inner-joined pairwise so correlations and spreads use shared observations.
- Screens pairs using Pearson correlation of daily close-to-close log returns.
- Tests the log-price relationship using Engle–Granger cointegration and applies Benjamini–Hochberg false-discovery-rate correction across scanned pairs. Correlation alone is never considered sufficient.
- Estimates a log-price hedge ratio, spread and z-score on a trailing window. Current spread statistics are fitted without including the current signal observation.
- Entry rules: z-score above the positive entry threshold -> SHORT SPREAD; below the negative entry threshold -> LONG SPREAD. Exit near the mean, on a stop boundary, loss of eligibility or maximum holding period.
- Explains both legs and estimates whole-share quantities from a gross-capital budget. For positive beta, LONG SPREAD means buy A and short beta-weighted B; SHORT SPREAD means short A and buy beta-weighted B.
- Provides a held-out pair walk-forward backtest with next-open execution, open-to-open marking, costs on position changes, trade ledger, cumulative return, Sharpe and maximum drawdown.

The synthetic pair universe is a deterministic machinery test with a planted cointegrated pair; the independent-random-walk universe is a negative control. Neither is real market data and neither demonstrates a live-market edge.

## Validation design

The project is conservative about temporal leakage.

- A signal formed at close t enters at the next session's open.
- In Strategy 1, if target and stop are both touched within one OHLC bar, the stop is assumed to occur first; gaps through a barrier are filled at the bar open.
- Incomplete holding-horizon labels are excluded.
- ML walk-forward folds train on earlier observations and purge the holding period before each test fold.
- Probability calibration uses chronological Platt scaling: calibration predictions are produced by a model trained on an earlier portion of the training window. If the calibration tail is too small or has only one class, raw probabilities are retained.
- A final chronological holdout is not used for model selection or calibration. A full holding-period gap is kept before the holdout so development labels cannot resolve inside holdout bars.
- Strategy 4 identifies Box–Jenkins differencing and AR/MA order on development data; test forecasts are re-estimated only on earlier observations and do not retune p, d or q on the test period.
- Strategy 4 pair identity is selected on the initial development segment. During test evaluation, hedge ratios, cointegration checks and spread z-score statistics use only observations strictly before each signal close.
- Pair signals are executed at the next open; the pair backtest marks each open position from one session's open to the next session's open. Both legs are represented by hedge-ratio-weighted notional returns.
- The synthetic controls check that the mechanics can distinguish planted structure from independent data, but synthetic tests are not evidence that real market data contains a profitable edge.
- Block-based tests and circular-shift diagnostics in the ML strategies reflect some serial dependence, but do not eliminate every source of selection bias. Avoid repeatedly tuning against a holdout.

AUC measures ranking ability, not profitability. Forecast MAE/RMSE measure prediction errors, not profitability. Trade returns should be read alongside baselines, costs, drawdown, short-selling assumptions, the effective number of independent episodes and the holdout sample size.

## Repository structure

~~~
.
├── app.py
├── engine.py
├── inference.py
├── validation.py
├── quant.py
├── time_series.py
├── pairs_trading.py
├── pages/
│   ├── 2_Multi_stock_and_Monte_Carlo.py
│   ├── 3_Quant_Probability_Strategy.py
│   └── 4_Time_Series_and_Pairs_Trading.py
├── test_engine.py
├── test_inference.py
├── test_quant.py
├── test_validation.py
├── test_strategy4.py
├── requirements.txt
└── .github/workflows/tests.yml
~~~

## Setup

Python 3.10+ is recommended.

~~~
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

## Run the application

~~~
streamlit run app.py
~~~

Use the Streamlit sidebar to switch between the single-stock ML page, multi-stock pooled strategy, probability / pricing strategy, and **Strategy 4 — Time Series & Pairs Trading**.

The application requires uploaded market data. No Reliance sample CSV is bundled.

## Input data

Upload daily OHLCV CSVs from NSE or TradingView. Required columns:

- Date/time
- Open
- High
- Low
- Close

Volume is recommended. The loader accepts common NSE and TradingView column names, comma-formatted numeric values, date strings, Unix timestamps and ISO timestamps.

- Strategy 1 can also use optional 1H and 30-minute TradingView exports. Intraday snapshots are used only for dates covered by the supplied files. Weekly features are resampled from daily data and use completed weeks only.
- Strategy 2 and Strategy 3 accept multiple daily files, one per stock.
- Strategy 4 accepts one daily file for its individual Box–Jenkins time-series forecast and at least two daily files for pair discovery. For pairs, the files should have overlapping dates and consistent corporate-action adjustment conventions. Intraday files are not accepted by Strategy 4.
- A minimum of 80 usable observations is required by the Strategy 4 time-series engine; pair discovery also requires at least 80 aligned observations in its estimation window.

For meaningful research, prefer multiple years of clean, corporate-action-adjusted data across a diversified set of liquid stocks. Keep the data source and adjustment conventions consistent across stocks.

## Run tests

~~~
python -m pytest -q
~~~

The test suite covers candle-pattern rules, causal feature construction, trade-label rules, neural-network gradients, CSV parsing, statistical routines, probability and option-pricing identities, rolling-backtest look-ahead checks, GARCH forecasts, portfolio-capacity filtering, negative controls, probability calibration, Strategy 4 stationarity/differencing and ARIMA estimation, pair eligibility and position rules, and next-open pair execution.

GitHub Actions runs compile checks and tests on pushes and pull requests.

## Important assumptions and limitations

1. GBM assumes a lognormal diffusion with modelled drift and volatility. Actual returns can exhibit jumps, fat tails, volatility clustering and regime changes.
2. GARCH forecasts conditional variance; it does not predict price direction and can fail to fit, in which case an EWMA estimate is used.
3. Markov states are discretizations of historical returns. Estimated transition probabilities can be unstable and may not persist.
4. Technical indicators and candlestick patterns are features, not independent sources of predictive information.
5. Box–Jenkins ARIMA is a linear time-series model. Daily stock-return predictability is often weak; ADF/KPSS outcomes and ACF/PACF patterns can change across regimes. A statistically selected model is not automatically a profitable strategy.
6. ADF and KPSS have different null hypotheses and finite-sample limitations. If they disagree or the first difference still fails stationarity checks, Strategy 4 deliberately abstains.
7. Correlation is not cointegration. Cointegration is not a guarantee that a spread will revert; relationships can break after structural changes.
8. Pair hedge ratios are estimated statistically, not guaranteed market-neutral exposures. Share quantities are rounded estimates; short-sale availability, borrow cost, margin and market impact are not modelled fully.
9. The default trading costs are flat assumptions. Real fees, taxes, bid-ask spreads, slippage, liquidity, financing and market impact vary by instrument and order.
10. A historical holdout is one market period. Repeatedly changing a strategy after inspecting holdout results turns that holdout into a development set.
11. Overlapping labels and correlated stocks mean raw row counts overstate independent evidence.
12. Derivative-pricing assumptions (including constant parameters, frictionless replication and European exercise) are theoretical simplifications.

Do not use strategy outputs as live trading instructions without independent validation, robust execution modelling and appropriate risk controls.
