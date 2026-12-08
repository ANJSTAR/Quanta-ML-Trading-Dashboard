"""Atomic local paper journal. No real orders and no seeded positions."""
import math
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path


def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS trades (
        id INTEGER PRIMARY KEY, recorded_at TEXT NOT NULL,
        ticker TEXT NOT NULL, price_date TEXT NOT NULL,
        signal TEXT NOT NULL CHECK(signal IN ('BUY','SHORT')),
        confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
        entry_price REAL NOT NULL CHECK(entry_price > 0),
        quantity INTEGER NOT NULL CHECK(quantity > 0),
        UNIQUE(ticker, price_date)
    )""")
    return db


def record_trade(path, ticker, price_date, signal, confidence, entry_price, quantity=1):
    if signal not in ("BUY", "SHORT"):
        raise ValueError("Only BUY and SHORT paper positions can be recorded.")
    date.fromisoformat(price_date)
    if not ticker or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Ticker and valid confidence are required.")
    if not math.isfinite(entry_price) or entry_price <= 0 or not isinstance(quantity, int) or quantity < 1:
        raise ValueError("Price and integer quantity must be positive.")
    db = connect(path)
    try:
        with db:
            cursor = db.execute("""INSERT INTO trades
                (recorded_at,ticker,price_date,signal,confidence,entry_price,quantity)
                VALUES (?,?,?,?,?,?,?) ON CONFLICT(ticker,price_date) DO NOTHING""",
                (datetime.now(timezone.utc).isoformat(), ticker, price_date, signal,
                 confidence, entry_price, quantity))
        return cursor.rowcount == 1
    finally:
        db.close()


def read_trades(path):
    db = connect(path)
    try:
        return [dict(row) for row in db.execute("SELECT * FROM trades ORDER BY recorded_at DESC, id DESC")]
    finally:
        db.close()
