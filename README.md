# Quanta ML Trading Dashboard

A Streamlit research dashboard for next-session direction in RELIANCE, TCS, INFY and HDFCBANK. Uses daily adjusted Yahoo Finance data, seven causal indicators, a Random Forest classifier and an optional local paper-position journal. No broker connection or automatic order execution.

## Run

Use Python 3.11 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. Select a stock and threshold. With no market-data connectivity, enable **Offline demo (synthetic prices)** to inspect the UI; demo data cannot be logged as a real paper position. Demo prices use a fixed historical date for reproducibility.

If Yahoo fails, the dashboard displays the error. Refresh market data clears cached results; automatic cache expiry is 15 minutes. Today's bar is excluded before 15:45 India time to avoid unfinished sessions. The displayed date and adjusted close are explicit; this is not an intraday price feed.

## Mental map

Prices → indicators → known next-day labels → chronological evaluation → final model → latest unlabeled row → BUY / SHORT / NO TRADE → optional paper journal.

## Features

| Input | Meaning | Calculation |
|---|---|---|
| MA_Ratio | Short versus medium trend | 20-session mean / 50-session mean |
| Daily_Return | Latest session change | close today / close yesterday − 1 |
| RSI | Recent gain/loss balance | 100 − 100 / (1 + mean gain / mean loss), 14 sessions |
| Volume_Ratio | Volume relative to recent activity | volume / 20-session mean volume |
| Lag_Return_1 | Previous session return | Daily_Return shifted by 1 |
| Lag_Return_2 | Return two sessions earlier | Daily_Return shifted by 2 |
| BB_Position | Position within Bollinger bands | (close − lower) / (upper − lower), 20 sessions ± 2 standard deviations |

The first 49 rows warm up the rolling averages. Flat prices use RSI 50 and Bollinger position 0.5; all-gain windows use RSI 100. A zero-volume window uses volume ratio zero. Invalid latest bars fail explicitly.

**Historical P/E and P/B were removed.** The old app divided every historical price by today's EPS and book value. That is not point-in-time fundamental data and can distort historical evaluation. A future fundamentals version needs dated financial statements. The name Quanta does not imply the repaired model uses fundamental inputs.

## Label and forecast — the key distinction

For a historical session t, `Target[t] = 1` when `Close[t+1] > Close[t]`, else 0 (flat is included in DOWN). The latest session has no known next close, so its target stays missing. It remains available for prediction and is excluded from training.

The old app dropped that latest row. It consequently displayed an older close and predicted a direction whose outcome was already present in the downloaded history. The repair predicts from the newest completed row.

Features only use current and earlier rows. Targets use the following session, only for supervised training and evaluation.

## Random Forest and validation

A forest combines 200 randomized decision trees. Each tree learns feature splits; averaging their leaf class probabilities produces the displayed UP vote. `min_samples_leaf=25`, `min_samples_split=80`, balanced class weights and seed 42 help constrain the model. These choices do not establish a profitable trading strategy.

At least 150 labeled sessions are required. The first 80% trains an evaluation model; one boundary row is purged so its forward label cannot touch the test period. The last 20% is held out. The dashboard compares direction accuracy to a constant prediction of the training set's majority class. Then a final model fits all known labels and predicts the latest unlabeled session.

The holdout is for inspection, not repeated strategy tuning. Repeatedly selecting thresholds or features using it compromises its independence. Accuracy excludes transaction costs and does not measure returns. Feature importance describes model splits, not causal importance. Vote fractions are not calibrated probabilities of profit.

## Signal example

For threshold 55%:

- UP vote 60% → BUY.
- UP vote 40% → SHORT, with DOWN vote 60%.
- UP vote 52% → NO TRADE.

A higher threshold can reduce signals; it does not guarantee higher realized accuracy. The model forecasts direction, not a price target or return magnitude. A SHORT signal is a paper research direction and may not correspond to an available executable product.

## Journal and P&L

The SQLite journal starts empty, records UTC timestamps, and permits one position per stock and source price date. It stores direction, model vote, adjusted entry close and quantity. It rejects NO TRADE records, invalid prices and duplicate positions.

BUY open P&L = (latest close − entry close) × quantity.
SHORT open P&L = (entry close − latest close) × quantity.

All recorded positions remain open: there is no automatic closing, next-day exit, realized-return accounting or portfolio capital model. This journal is not a backtest. Prices exclude fees and slippage; adjusted historical prices can be revised after corporate actions. Do not compare the total with a broker balance.

Default location: `data/paper_trades.sqlite3`. Set `QUANTA_LEDGER_PATH` to a writable path on a persistent volume for hosted use. A local file is not permanent cloud storage. Download CSV backups before redeploying. Legacy `permanent_trading_db*` shelve files are left untouched and are not imported automatically: they may include a fabricated seeded row.

## Files

| File | Responsibility |
|---|---|
| app.py | Streamlit UI, cached market loading, chart and journal controls |
| pipeline.py | Indicators, labels, holdout evaluation and final forecast |
| signals.py | BUY / SHORT / NO TRADE threshold rules |
| ledger.py | Validated SQLite writes and reads |
| test_core.py | Signal and journal regression tests, standard library only |
| test_pipeline.py | Latest row, causal features, edge cases and model smoke tests |
| requirements.txt | Supported dependency ranges |
| .github/workflows/tests.yml | CI tests on Python 3.11 |

## Checks

```sh
python -m unittest discover -v
```

Core-only checks do not need third-party packages:

```sh
python -m unittest discover -p test_core.py -v
```

## Troubleshooting

- **No market data / rate limit:** refresh after a delay, verify internet access, or use offline demo. The app does not silently substitute synthetic prices.
- **No module named streamlit:** activate the virtual environment and install requirements with that interpreter.
- **Database error:** check write permissions or choose another `QUANTA_LEDGER_PATH`. Price analysis can still display.
- **Older records missing:** the new journal intentionally does not trust/import the old shelve database. Keep it backed up for separate review.
- **Works locally, loses history on hosting:** the host has ephemeral storage; configure persistent storage and download backups.

## Repair verification status

On the repair workstation, all five standard-library signal/journal tests and Python syntax compilation passed. Full ML/UI tests could not run there because the environment could not resolve package servers and had no pandas, NumPy, scikit-learn, Streamlit or yfinance installed. A passing full suite and a live Yahoo/UI check are still required before calling the deployment verified.
