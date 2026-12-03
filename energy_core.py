"""
Core logic for the Smart AI-Based Energy Consumption Forecasting app.

Pure functions / small classes with no file-system side effects, so they can be
cached and reused by the Streamlit UI (app.py) or imported in notebooks.

Pipeline: load -> preprocess -> EDA tables -> forecast (Gradient Boosting or
LSTM) -> K-Means clustering of daily profiles -> optimisation suggestions.
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from math import sqrt

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/"
    "household_power_consumption.zip"
)
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ENERGY_HINTS = ("power", "energy", "consumption", "kwh", "active", "load", "usage")
DATETIME_HINTS = ("datetime", "timestamp", "date", "time")
LAGS = [1, 2, 3, 6, 12, 24, 48, 168]  # hours


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def generate_sample_data(days: int = 365, seed: int = 42) -> pd.DataFrame:
    """Synthetic hourly household consumption with daily/weekly/yearly cycles."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=days * 24, freq="h")
    hour = idx.hour.values
    dow = idx.dayofweek.values
    doy = idx.dayofyear.values

    morning = 0.9 * np.exp(-0.5 * ((hour - 7.5) / 1.5) ** 2)
    evening = 1.4 * np.exp(-0.5 * ((hour - 19.5) / 2.0) ** 2)
    base = 0.6 + morning + evening
    weekend = np.where(dow >= 5, 0.25 * np.exp(-0.5 * ((hour - 12) / 4) ** 2) + 0.1, 0.0)
    season = 0.35 * np.cos(2 * np.pi * (doy - 15) / 365)  # winter peak
    noise = rng.normal(0, 0.12, len(idx))
    power = np.clip(base + weekend + season + noise, 0.05, None)

    return pd.DataFrame({"datetime": idx, "Global_active_power": power.round(4)})


def load_uci_dataset() -> pd.DataFrame:  # pragma: no cover - needs network
    """Download the UCI household power consumption dataset (~20 MB zip)."""
    import requests

    resp = requests.get(UCI_URL, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as fh:
            df = pd.read_csv(fh, sep=";", na_values=["?"], low_memory=False)
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S"
    )
    return df.drop(columns=["Date", "Time"])


def read_uploaded(file_or_path) -> pd.DataFrame:
    """Read a CSV / Excel upload (file-like object or path)."""
    name = getattr(file_or_path, "name", str(file_or_path)).lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_or_path)
    try:
        return pd.read_csv(file_or_path, sep=None, engine="python")
    except Exception:
        if hasattr(file_or_path, "seek"):
            file_or_path.seek(0)
        return pd.read_csv(file_or_path)


def guess_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """Best-guess (datetime column, energy column) for a raw dataframe."""
    cols = list(df.columns)
    dt_col = None
    for hint in DATETIME_HINTS:
        dt_col = next((c for c in cols if hint == str(c).lower()), None) or next(
            (c for c in cols if hint in str(c).lower()), None
        )
        if dt_col:
            break
    numeric = [c for c in df.select_dtypes("number").columns if c != dt_col]
    en_col = next(
        (c for c in numeric if any(h in str(c).lower() for h in ENERGY_HINTS)), None
    ) or (numeric[0] if numeric else None)
    return dt_col, en_col


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def preprocess(df: pd.DataFrame, dt_col: str, value_col: str) -> pd.DataFrame:
    """Return an hourly, gap-filled frame with the target and time features."""
    out = df[[dt_col, value_col]].copy()
    out[dt_col] = pd.to_datetime(out[dt_col], errors="coerce")
    out[value_col] = pd.to_numeric(out[value_col], errors="coerce")
    out = out.dropna(subset=[dt_col]).sort_values(dt_col)
    out = out.set_index(dt_col)
    out = out[~out.index.duplicated(keep="first")]

    hourly = out[value_col].resample("h").mean()
    hourly = hourly.interpolate(limit_direction="both")  # fill gaps
    hourly = hourly.ffill().bfill()

    res = hourly.to_frame("consumption")
    res.index.name = "datetime"
    res["hour"] = res.index.hour
    res["day_of_week"] = res.index.dayofweek
    res["month"] = res.index.month
    res["is_weekend"] = (res["day_of_week"] >= 5).astype(int)
    return res


def data_summary(df: pd.DataFrame) -> dict:
    s = df["consumption"]
    return {
        "rows": len(df),
        "start": df.index.min(),
        "end": df.index.max(),
        "days": (df.index.max() - df.index.min()).days + 1,
        "mean": float(s.mean()),
        "std": float(s.std()),
        "min": float(s.min()),
        "max": float(s.max()),
    }


# --------------------------------------------------------------------------- #
# EDA tables
# --------------------------------------------------------------------------- #
def eda_tables(df: pd.DataFrame) -> dict:
    return {
        "hourly": df.groupby("hour")["consumption"].mean(),
        "daily": df.groupby("day_of_week")["consumption"].mean().reindex(range(7)),
        "monthly": df.groupby("month")["consumption"].mean(),
        "weekend": df.groupby("is_weekend")["consumption"].mean(),
        "heatmap": df.pivot_table(
            values="consumption", index="day_of_week", columns="hour", aggfunc="mean"
        ).reindex(range(7)),
    }


# --------------------------------------------------------------------------- #
# Forecasting
# --------------------------------------------------------------------------- #
def _calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * index.hour / 24),
            "hour_cos": np.cos(2 * np.pi * index.hour / 24),
            "dow": index.dayofweek,
            "is_weekend": (index.dayofweek >= 5).astype(int),
            "month": index.month,
        },
        index=index,
    )


def _usable_lags(n: int) -> list[int]:
    return [l for l in LAGS if l < max(n // 4, 2)] or [1]


def metrics(actual, pred) -> dict:
    actual, pred = np.asarray(actual).ravel(), np.asarray(pred).ravel()
    mse = mean_squared_error(actual, pred)
    denom = np.where(np.abs(actual) < 1e-8, np.nan, np.abs(actual))
    mape = float(np.nanmean(np.abs(actual - pred) / denom) * 100)
    return {
        "MAE": float(mean_absolute_error(actual, pred)),
        "RMSE": float(sqrt(mse)),
        "MAPE %": mape,
    }


@dataclass
class ForecastResult:
    model_name: str
    test_index: pd.DatetimeIndex
    test_actual: np.ndarray
    test_pred: np.ndarray
    baseline_pred: np.ndarray            # naive: same hour yesterday
    metrics: dict
    baseline_metrics: dict
    future: pd.Series                    # indexed by datetime
    history: list = field(default_factory=list)  # LSTM loss history


class GBForecaster:
    """Lag-feature HistGradientBoosting model, recursive multi-step forecasting."""

    name = "Gradient Boosting (fast)"

    def __init__(self, lags: list[int] | None = None, random_state: int = 42):
        self.lags = lags
        self.model = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.07, random_state=random_state
        )

    def _frame(self, series: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
        X = _calendar_features(series.index)
        for l in self.lags:
            X[f"lag_{l}"] = series.shift(l)
        X = X.dropna()
        return X, series.loc[X.index]

    def fit(self, series: pd.Series):
        if self.lags is None:
            self.lags = _usable_lags(len(series))
        X, y = self._frame(series)
        self.columns_ = list(X.columns)
        self.model.fit(X, y)
        return self

    def predict_aligned(self, series: pd.Series) -> pd.Series:
        """One-step-ahead predictions using true lags."""
        X, _ = self._frame(series)
        return pd.Series(self.model.predict(X[self.columns_]), index=X.index)

    def forecast(self, series: pd.Series, steps: int) -> pd.Series:
        hist = list(series.values[-max(self.lags):])
        idx = pd.date_range(series.index[-1] + pd.Timedelta(hours=1), periods=steps, freq="h")
        cal = _calendar_features(idx)
        preds = []
        for i in range(steps):
            row = cal.iloc[i].to_dict()
            for l in self.lags:
                row[f"lag_{l}"] = hist[-l]
            x = pd.DataFrame([row])[self.columns_]
            p = float(self.model.predict(x)[0])
            preds.append(p)
            hist.append(p)
        return pd.Series(preds, index=idx, name="forecast")


class LSTMForecaster:
    """The original project's stacked-LSTM model (requires TensorFlow)."""

    name = "LSTM (TensorFlow)"

    def __init__(self, n_steps: int = 24, epochs: int = 8, random_state: int = 42):
        self.n_steps, self.epochs, self.random_state = n_steps, epochs, random_state
        self.scaler = MinMaxScaler()
        self.model = None
        self.history = []

    @staticmethod
    def available() -> bool:
        try:
            import tensorflow  # noqa: F401
            return True
        except Exception:
            return False

    def _seq(self, arr: np.ndarray):
        X = np.stack([arr[i:i + self.n_steps] for i in range(len(arr) - self.n_steps)])
        y = arr[self.n_steps:]
        return X.reshape(len(X), self.n_steps, 1), y

    def fit(self, series: pd.Series):
        import tensorflow as tf
        from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
        from tensorflow.keras.models import Sequential

        tf.keras.utils.set_random_seed(self.random_state)
        scaled = self.scaler.fit_transform(series.values.reshape(-1, 1)).ravel()
        X, y = self._seq(scaled)
        self.model = Sequential([
            Input(shape=(self.n_steps, 1)),
            LSTM(50, return_sequences=True), Dropout(0.2),
            LSTM(50), Dropout(0.2),
            Dense(1),
        ])
        self.model.compile(optimizer="adam", loss="mean_squared_error")
        h = self.model.fit(X, y, epochs=self.epochs, batch_size=64,
                           validation_split=0.2, verbose=0)
        self.history = [h.history["loss"], h.history["val_loss"]]
        return self

    def predict_aligned(self, series: pd.Series) -> pd.Series:
        scaled = self.scaler.transform(series.values.reshape(-1, 1)).ravel()
        X, _ = self._seq(scaled)
        p = self.model.predict(X, verbose=0)
        p = self.scaler.inverse_transform(p).ravel()
        return pd.Series(p, index=series.index[self.n_steps:])

    def forecast(self, series: pd.Series, steps: int) -> pd.Series:
        scaled = self.scaler.transform(series.values[-self.n_steps:].reshape(-1, 1)).ravel()
        batch = scaled.reshape(1, self.n_steps, 1)
        out = []
        for _ in range(steps):
            p = float(self.model.predict(batch, verbose=0)[0, 0])
            out.append(p)
            batch = np.concatenate([batch[:, 1:, :], [[[p]]]], axis=1)
        vals = self.scaler.inverse_transform(np.array(out).reshape(-1, 1)).ravel()
        idx = pd.date_range(series.index[-1] + pd.Timedelta(hours=1), periods=steps, freq="h")
        return pd.Series(vals, index=idx, name="forecast")


def run_forecast(df: pd.DataFrame, model_kind: str, days_ahead: int,
                 test_frac: float = 0.2, epochs: int = 8) -> ForecastResult:
    """Train on the first (1-test_frac) of data, evaluate on the rest, then forecast."""
    series = df["consumption"].astype(float)
    n = len(series)
    if n < 24 * 14:
        raise ValueError("Need at least 14 days of hourly data to forecast.")
    split = int(n * (1 - test_frac))
    train, full = series.iloc[:split], series

    model = GBForecaster() if model_kind == "gb" else LSTMForecaster(epochs=epochs)
    model.fit(train)

    # One-step-ahead evaluation on the held-out tail (true lags available)
    pred_all = model.predict_aligned(full)
    test_idx = pred_all.index[pred_all.index >= series.index[split]]
    actual = series.loc[test_idx].values
    pred = pred_all.loc[test_idx].values
    baseline = series.shift(24).loc[test_idx].bfill().values

    # Refit on everything for the future forecast (cheap for GB; LSTM reuses weights)
    if model_kind == "gb":
        model = GBForecaster().fit(full)
    future = model.forecast(full, days_ahead * 24)

    return ForecastResult(
        model_name=model.name,
        test_index=test_idx,
        test_actual=actual,
        test_pred=pred,
        baseline_pred=baseline,
        metrics=metrics(actual, pred),
        baseline_metrics=metrics(actual, baseline),
        future=future,
        history=getattr(model, "history", []),
    )


# --------------------------------------------------------------------------- #
# Clustering + optimisation suggestions
# --------------------------------------------------------------------------- #
@dataclass
class ClusterResult:
    profiles: pd.DataFrame        # days x 24h, with 'cluster' column
    pca_xy: np.ndarray
    explained: np.ndarray
    silhouette: float
    centers: pd.DataFrame         # clusters x 24h (original units)
    sizes: pd.Series
    suggestions: list[dict]


def cluster_days(df: pd.DataFrame, n_clusters: int = 3) -> ClusterResult:
    profiles = df.pivot_table(
        index=df.index.date, columns="hour", values="consumption", aggfunc="mean"
    )
    profiles = profiles.dropna(thresh=20).ffill(axis=1).bfill(axis=1).dropna()
    if len(profiles) < n_clusters * 2:
        raise ValueError("Not enough complete days to cluster.")

    scaled = StandardScaler().fit_transform(profiles)
    pca = PCA(n_components=2, random_state=42)
    xy = pca.fit_transform(scaled)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(scaled)
    sil = float(silhouette_score(scaled, labels))

    prof = profiles.copy()
    prof["cluster"] = labels
    centers = prof.groupby("cluster").mean()
    sizes = prof["cluster"].value_counts().sort_index()

    return ClusterResult(prof, xy, pca.explained_variance_ratio_, sil, centers, sizes,
                         optimisation_suggestions(centers, sizes))


def optimisation_suggestions(centers: pd.DataFrame, sizes: pd.Series) -> list[dict]:
    """Rule-based recommendations per usage cluster (same rules as the original script)."""
    out = []
    avgs = centers.mean(axis=1)
    rank = avgs.rank(ascending=False, method="first").astype(int)
    n = len(centers)

    for c, pattern in centers.iterrows():
        avg = float(pattern.mean())
        peak_hours = pattern.sort_values(ascending=False).index[:3].tolist()
        low_hours = pattern.sort_values().index[:3].tolist()
        peak_avg = float(pattern[peak_hours].mean())
        low_avg = float(pattern[low_hours].mean())
        shift_saving = (peak_avg - low_avg) * len(peak_hours)
        saving_pct = shift_saving / float(pattern.sum()) * 100

        tips = []
        if peak_avg > 1.5 * avg:
            tips.append(("High peak alert",
                         "Peak usage is far above the daily average. Shift energy-intensive "
                         "activities (laundry, dishwasher, EV charging) to off-peak hours, "
                         "consider storage, and use automated load management."))
        else:
            tips.append(("Moderate peak usage",
                         "Peak usage is fairly balanced. Schedule heavy appliances off-peak "
                         "and monitor for unexpected spikes."))

        diffs = pattern.diff().abs().dropna()
        if diffs.max() > 0.25 * avg:
            h = int(diffs.idxmax())
            tips.append(("Rapid consumption change",
                         f"Sharp jump between {h - 1:02d}:00 and {h:02d}:00. Check which "
                         "equipment switches on then and stagger start-up times."))
        else:
            tips.append(("Stable pattern",
                         "Consumption changes gradually through the day. Keep monitoring "
                         "for sudden changes."))

        if rank[c] == 1:
            tips.append(("Highest-consumption cluster",
                         "Run an energy audit, upgrade to efficient appliances and set a "
                         "plan to move these days toward your lower-usage pattern."))
        elif rank[c] == n:
            tips.append(("Most efficient cluster",
                         "This is your best-performing pattern. Maintain current habits "
                         "and look for small additional savings."))
        else:
            tips.append(("Moderate consumption level",
                         "Learn from your lower-consumption days and aim to shift more "
                         "days to your most efficient pattern."))

        out.append({
            "cluster": int(c),
            "days": int(sizes.loc[c]),
            "avg": avg,
            "peak_hours": peak_hours,
            "low_hours": low_hours,
            "saving": float(shift_saving),
            "saving_pct": float(saving_pct),
            "tips": tips,
        })
    return out
