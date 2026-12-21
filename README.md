# Quant_exchange — Quantitative Trading Research Lab

A Python/Streamlit research project for studying trade classification, probability models, volatility, market regimes, derivative pricing, and portfolio risk using historical OHLCV data.

> **Research and paper-trading software only.** The project does not provide reliable price forecasts or establish a profitable trading edge. A model probability is an estimate under its training and validation assumptions, not a guarantee.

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

## Validation design

The project is conservative about overlapping trade labels.

- A signal formed at close t enters at the next session's open.
- If target and stop are both touched within one OHLC bar, the stop is assumed to occur first.
- Gaps through a barrier are filled at the bar open.
- Incomplete holding-horizon labels are excluded.
- Walk-forward folds train on earlier observations and purge the holding period before each test fold.
- Probability calibration uses chronological Platt scaling: calibration predictions are produced by a model trained on an earlier portion of the training window. If the calibration tail is too small or has only one class, raw probabilities are retained.
- A final chronological holdout is not used for model selection or calibration. A full holding-period gap is kept before the holdout so development labels cannot resolve inside holdout bars.
- Live models are refit on all matured labelled observations only after the holdout report is computed.
- In the ML strategy, the backtest TAKE rule matches the live rule: both the selected-model probability and the five-model ensemble mean must meet the configured threshold.
- Block-based tests and circular-shift diagnostics reflect some serial dependence, but do not eliminate every source of selection bias. Avoid repeatedly tuning against the holdout.

AUC measures ranking ability, not profitability. Brier score and log-loss assess probability quality. Trade returns should be read alongside baselines, costs, the effective number of non-overlapping episodes and the holdout sample size.

## Repository structure

~~~
.
├── app.py
├── engine.py
├── inference.py
├── validation.py
├── quant.py
├── pages/
│   ├── 2_Multi_stock_and_Monte_Carlo.py
│   └── 3_Quant_Probability_Strategy.py
├── test_engine.py
├── test_inference.py
├── test_quant.py
├── test_validation.py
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

Use the Streamlit sidebar to switch between the single-stock ML page, the multi-stock pooled strategy, and the probability / pricing strategy.

The application requires uploaded market data. No Reliance sample CSV is bundled.

## Input data

Upload daily OHLCV CSVs from NSE or TradingView. Required columns:

- Date/time
- Open
- High
- Low
- Close

Volume is recommended. The loader accepts common NSE and TradingView column names, comma-formatted numeric values, date strings, Unix timestamps and ISO timestamps.

For Strategy 1, optional 1H and 30-minute TradingView exports can be provided. Intraday snapshots are used only for dates covered by the supplied files. Weekly features are resampled from daily data and use completed weeks only.

For meaningful research, prefer multiple years of clean, corporate-action-adjusted data across a diversified set of liquid stocks. Keep the data source and adjustment conventions consistent across stocks.

## Run tests

~~~
python -m pytest -q
~~~

The test suite covers candle-pattern rules, causal feature construction, trade-label rules, neural-network gradients, CSV parsing, statistical routines, probability and option-pricing identities, rolling-backtest look-ahead checks, GARCH forecasts, portfolio-capacity filtering, negative controls and probability calibration.

GitHub Actions runs the tests on pushes and pull requests.

## Important assumptions and limitations

1. GBM assumes a lognormal diffusion with modelled drift and volatility. Actual returns can exhibit jumps, fat tails, volatility clustering and regime changes.
2. GARCH forecasts conditional variance; it does not predict price direction and can fail to fit, in which case an EWMA estimate is used.
3. Markov states are discretizations of historical returns. Estimated transition probabilities can be unstable and may not persist.
4. Technical indicators and candlestick patterns are features, not independent sources of predictive information.
5. The default trading cost is a flat assumption. Real fees, taxes, bid-ask spreads, slippage, liquidity and market impact vary by instrument and order.
6. The holdout is one historical period. Repeatedly changing the strategy after inspecting it turns it into a development set.
7. Overlapping labels and correlated stocks mean the raw row count overstates independent evidence.
8. Derivative-pricing assumptions (including constant parameters, frictionless replication and European exercise) are theoretical simplifications.

Do not use strategy outputs as live trading instructions without independent validation, robust execution modelling and appropriate risk controls.
