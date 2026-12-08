"""Causal daily indicators, held-out evaluation, then latest-row prediction."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

FEATURES = ["MA_Ratio", "Daily_Return", "RSI", "Volume_Ratio", "Lag_Return_1", "Lag_Return_2", "BB_Position"]


def build_features(history):
    required = ["Close", "Volume"]
    if not set(required).issubset(history.columns):
        raise ValueError("Price history must include Close and Volume.")
    df = history[required].copy().sort_index()
    df = df.loc[~df.index.duplicated(keep="last")]
    for column in required:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=required)
    df = df.loc[(df.Close > 0) & (df.Volume >= 0)]
    close = df.Close
    ma20 = close.rolling(20).mean()
    ma50 = close.rolling(50).mean()
    df["MA_Ratio"] = ma20 / ma50
    df["Daily_Return"] = close.pct_change(fill_method=None)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    df["RSI"] = rsi.mask((loss == 0) & (gain == 0), 50)
    volume_mean = df.Volume.rolling(20).mean()
    df["Volume_Ratio"] = (df.Volume / volume_mean.replace(0, np.nan)).mask(volume_mean == 0, 0)
    df["Lag_Return_1"] = df.Daily_Return.shift(1)
    df["Lag_Return_2"] = df.Daily_Return.shift(2)
    width = 4 * close.rolling(20).std()
    df["BB_Position"] = ((close - (ma20 - width / 2)) / width.replace(0, np.nan)).mask(width == 0, 0.5)
    tomorrow = close.shift(-1)
    # Keep the newest row for inference: its future label is unknown, not DOWN.
    df["Target"] = (tomorrow > close).astype(float).where(tomorrow.notna())
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
    if df.empty or df.index[-1] != history.sort_index().index[-1]:
        raise ValueError("The latest bar is invalid or there are fewer than 50 usable sessions.")
    return df


def new_model():
    return RandomForestClassifier(n_estimators=200, min_samples_split=80,
                                  min_samples_leaf=25, class_weight="balanced",
                                  random_state=42, n_jobs=-1)


def probability_up(model, features):
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(features))
    return model.predict_proba(features)[:, classes.index(1)]


def fit_pipeline(data):
    labeled = data.dropna(subset=["Target"])
    if len(labeled) < 150:
        raise ValueError("At least 150 labeled sessions are needed for chronological evaluation.")
    cut = int(len(labeled) * 0.8)
    train, test = labeled.iloc[:cut - 1], labeled.iloc[cut:]
    if train.Target.nunique() < 2:
        raise ValueError("Training history needs both UP and DOWN outcomes.")
    model = new_model()
    model.fit(train[FEATURES], train.Target.astype(int))
    accuracy = accuracy_score(test.Target, model.predict(test[FEATURES]))
    majority = int(train.Target.mode().iloc[0])
    baseline = accuracy_score(test.Target, np.full(len(test), majority))
    model.fit(labeled[FEATURES], labeled.Target.astype(int))
    return {"up_probability": float(probability_up(model, data[FEATURES].tail(1))[0]),
            "accuracy": float(accuracy), "baseline_accuracy": float(baseline),
            "test_rows": len(test), "test_start": str(test.index[0].date()),
            "test_end": str(test.index[-1].date()),
            "importance": pd.DataFrame({"feature": FEATURES, "importance": model.feature_importances_}).sort_values("importance", ascending=False)}


def demo_history():
    rng = np.random.default_rng(42)
    index = pd.bdate_range(end="2026-06-15", periods=800)
    return pd.DataFrame({"Close": 1000 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, len(index)))),
                         "Volume": rng.integers(100000, 2000000, len(index))}, index=index)
