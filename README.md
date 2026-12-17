<<<<<<< HEAD
# Algo Lab - take / skip model for paper trading

## Run
    pip install -r requirements.txt
    streamlit run app.py                      # upload CSV in the sidebar
    python engine.py your_daily.csv           # same thing from the terminal
    python engine.py daily.csv --h1 h1.csv --m30 m30.csv --direction long --tp 0.10 --sl 0.10
    python tests/test_engine.py               # 7 correctness tests

## Getting data out of TradingView
Chart -> set the timeframe (1D, 1H, 30m) -> layout menu (top right) -> **Export chart data...** -> Time format "ISO" or "UNIX" -> save the CSV.
Repeat once per timeframe. Daily goes in the main slot; 1H and 30m go in the optional slots. Weekly is built from daily automatically.
(Export needs a paid TradingView plan. NSE "Quote-Equity" downloads work as-is.)

## Files
- engine.py  loader, 20 candlestick patterns, SMA/EMA, support/resistance, 1D/1W/1H/30m features, triple-barrier labels,
             NumPy neural net (back-prop + gradient descent), 4 sklearn models, walk-forward CV, significance test, report
- app.py     Streamlit UI
- tests/     pattern definitions, no-look-ahead, gradient check, label rules, CSV formats
=======
# Quant_exchange
>>>>>>> 8942658cda402c8fa17af837235e16a0b9781471
