"""Streamlit entry point: streamlit run app.py."""
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
import yfinance as yf

from ledger import read_trades, record_trade
from pipeline import build_features, demo_history, fit_pipeline
from signals import select_signal

st.set_page_config(page_title="Quanta ML", page_icon="📊", layout="wide")
st.title("Quanta ML Trading Dashboard")
st.caption("Next-session direction research and a local paper-position journal")
ticker = st.sidebar.selectbox("Stock", ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"])
threshold = st.sidebar.slider("Signal threshold (%)", 51, 80, 55) / 100
demo = st.sidebar.toggle("Offline demo (synthetic prices)", value=False)
quantity = st.sidebar.number_input("Paper quantity", min_value=1, max_value=100000, value=1)
st.sidebar.caption("Only completed daily bars are used. Model vote fractions are not calibrated success probabilities.")
if st.sidebar.button("Refresh market data"):
    st.cache_data.clear()
    st.rerun()


@st.cache_data(ttl=900, show_spinner=False)
def load_history(symbol):
    history = yf.Ticker(symbol).history(period="5y", interval="1d", auto_adjust=True)
    if history.empty:
        raise ValueError("Yahoo Finance returned no prices. Retry later or use offline demo.")
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    dates = pd.DatetimeIndex(history.index)
    if dates.tz is not None:
        dates = dates.tz_convert("Asia/Kolkata")
    if (now.hour, now.minute) < (15, 45):
        history = history.loc[dates.date < now.date()]
    if history.empty:
        raise ValueError("No completed daily bars are available.")
    return history


@st.cache_data(ttl=900, show_spinner=False)
def analyze(history):
    data = build_features(history)
    return data, fit_pipeline(data)


try:
    with st.spinner("Preparing prices, indicators and chronological validation…"):
        history = demo_history() if demo else load_history(ticker)
        data, result = analyze(history)
except Exception as exc:
    st.error(f"Could not prepare the dashboard: {type(exc).__name__}: {exc}")
    st.info("Use Refresh market data to retry. Offline demo exercises the dashboard without Yahoo access.")
    st.stop()

if demo:
    st.warning("DEMO: synthetic prices and metrics. Paper ledger writes are disabled.")
last = data.iloc[-1]
price = float(last["Close"])
bar_date = data.index[-1].date().isoformat()
up_probability = result["up_probability"]
signal, confidence = select_signal(up_probability, threshold)
st.subheader(f"{ticker} · next session after {bar_date}")
a, b, c = st.columns(3)
a.metric("Signal", signal)
b.metric("Model UP vote", f"{up_probability:.1%}")
c.metric("Latest completed close", f"₹{price:,.2f}")
st.caption(f"Price basis: split/dividend-adjusted daily close dated {bar_date}; this is not an executable live quote.")
if not demo:
    age = (datetime.now(ZoneInfo("Asia/Kolkata")).date() - data.index[-1].date()).days
    if age > 4:
        st.warning(f"The latest price is {age} calendar days old. Check the data source before using this signal.")

st.subheader("Chronological holdout evaluation")
a, b, c = st.columns(3)
a.metric("Direction accuracy", f"{result['accuracy']:.1%}")
b.metric("Training-majority baseline", f"{result['baseline_accuracy']:.1%}")
c.metric("Unseen test sessions", result["test_rows"])
st.caption(f"Held-out period: {result['test_start']} to {result['test_end']}. The final forecast is fitted on all known labels after evaluation. These are direction metrics, not strategy returns.")
with st.expander("Indicators and model details"):
    st.write("Random Forest: 200 trees, minimum leaf size 25, balanced class weights, fixed seed 42. First 80% trains the evaluation model; one boundary row is purged before the final 20% test period.")
    st.dataframe(result["importance"], use_container_width=True)
    st.dataframe(data.tail(10), use_container_width=True)

st.subheader("Paper-position journal")
st.caption("Stored in SQLite on this host. Cloud restarts/redeployments may erase local files; download backups or configure QUANTA_LEDGER_PATH on a persistent volume. Older shelve files are left untouched.")
db_path = Path(os.environ.get("QUANTA_LEDGER_PATH", str(Path(__file__).parent / "data" / "paper_trades.sqlite3")))
try:
    if st.button("Log this paper position", disabled=demo or signal == "NO TRADE"):
        added = record_trade(db_path, ticker, bar_date, signal, confidence, price, quantity)
        st.success("Paper position recorded." if added else "A position for this stock and price date is already recorded.")
    trades = pd.DataFrame(read_trades(db_path))
    if trades.empty:
        st.info("No paper positions recorded yet.")
    else:
        st.download_button("Download all positions (CSV)", trades.to_csv(index=False), "quanta-paper-trades.csv", "text/csv")
        selected = trades.loc[trades["ticker"] == ticker].copy()
        if not selected.empty and not demo:
            direction = selected["signal"].map({"BUY": 1, "SHORT": -1})
            selected["unrealized_pnl_rupees"] = (price - selected["entry_price"]) * direction * selected["quantity"]
            st.metric("Open paper P&L at latest close", f"₹{selected['unrealized_pnl_rupees'].sum():,.2f}")
        st.dataframe(selected, use_container_width=True)
        st.caption("All positions remain open. P&L excludes fees, slippage and execution constraints; adjusted prices may change after corporate actions.")
except (OSError, sqlite3.Error) as exc:
    st.error(f"The journal is unavailable: {exc}. Check the configured storage path and write permissions.")

st.subheader("Recent completed closes")
st.line_chart(data["Close"].tail(100))
