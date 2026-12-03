"""Streamlit app: Smart AI-Based Energy Consumption Forecasting & Optimization."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import energy_core as ec

st.set_page_config(
    page_title="Energy Forecasting & Optimization",
    page_icon="⚡",
    layout="wide",
)

PALETTE = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c"]
LSTM_OK = ec.LSTMForecaster.available()


# ----------------------------- cached helpers ------------------------------ #
@st.cache_data(show_spinner=False)
def cached_sample(days: int) -> pd.DataFrame:
    return ec.generate_sample_data(days)


@st.cache_data(show_spinner="Downloading UCI dataset (~20 MB)…", ttl=24 * 3600)
def cached_uci() -> pd.DataFrame:
    return ec.load_uci_dataset()


@st.cache_data(show_spinner=False)
def cached_preprocess(df, dt_col, val_col):
    return ec.preprocess(df, dt_col, val_col)


@st.cache_data(show_spinner="Training forecasting model…")
def cached_forecast(df, kind, days_ahead, epochs):
    return ec.run_forecast(df, kind, days_ahead, epochs=epochs)


@st.cache_data(show_spinner=False)
def cached_clusters(df, k):
    return ec.cluster_days(df, k)


def style(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.1))
    return fig


# --------------------------------- sidebar --------------------------------- #
st.sidebar.title("⚡ Energy Forecasting")
source = st.sidebar.radio(
    "Data source",
    ["Demo (synthetic)", "Upload CSV / Excel", "UCI household dataset"],
    help="The UCI dataset has ~2M rows and is downloaded on first use.",
)

raw = None
if source == "Demo (synthetic)":
    days = st.sidebar.slider("Days of demo data", 60, 730, 365, step=30)
    raw = cached_sample(days)
elif source == "Upload CSV / Excel":
    up = st.sidebar.file_uploader("Upload data", type=["csv", "xlsx", "xls"])
    if up is not None:
        try:
            raw = ec.read_uploaded(up)
        except Exception as e:
            st.sidebar.error(f"Could not read file: {e}")
else:
    try:
        raw = cached_uci()
    except Exception as e:
        st.sidebar.error(f"Download failed ({e}). Try the demo or upload your own file.")

if raw is None:
    st.title("⚡ Smart AI-Based Energy Consumption Forecasting")
    st.info("Choose a data source in the sidebar to begin. Upload a file with a "
            "date/time column and a numeric energy-consumption column.")
    st.stop()

dt_guess, val_guess = ec.guess_columns(raw)
cols = list(raw.columns)
numeric_cols = list(raw.select_dtypes("number").columns)
if not numeric_cols:
    st.error("No numeric columns found in the data.")
    st.stop()

with st.sidebar.expander("Column mapping", expanded=source == "Upload CSV / Excel"):
    dt_col = st.selectbox("Datetime column", cols,
                          index=cols.index(dt_guess) if dt_guess in cols else 0)
    val_col = st.selectbox("Energy column", numeric_cols,
                           index=numeric_cols.index(val_guess) if val_guess in numeric_cols else 0)

try:
    df = cached_preprocess(raw, dt_col, val_col)
    if len(df) < 24 * 14:
        raise ValueError("Need at least 14 days of data (hourly or finer).")
except Exception as e:
    st.error(f"Preprocessing failed: {e}")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.subheader("Forecast settings")
model_options = {"Gradient Boosting (fast)": "gb"}
if LSTM_OK:
    model_options["LSTM (TensorFlow)"] = "lstm"
model_label = st.sidebar.selectbox("Model", list(model_options))
if not LSTM_OK:
    st.sidebar.caption("LSTM is available when TensorFlow is installed "
                       "(`pip install -r requirements-lstm.txt`).")
horizon = st.sidebar.slider("Forecast horizon (days)", 1, 14, 7)
epochs = st.sidebar.slider("LSTM epochs", 2, 30, 8) if LSTM_OK else 8
k = st.sidebar.slider("Usage clusters (K-Means)", 2, 6, 3)

# ---------------------------------- header --------------------------------- #
st.title("⚡ Smart AI-Based Energy Consumption Forecasting & Optimization")
s = ec.data_summary(df)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Hourly records", f"{s['rows']:,}")
c2.metric("Period", f"{s['days']} days", f"{s['start']:%d %b %Y} → {s['end']:%d %b %Y}",
          delta_color="off")
c3.metric("Mean consumption", f"{s['mean']:.3f}")
c4.metric("Peak (hourly)", f"{s['max']:.3f}")

tab_eda, tab_fc, tab_cl, tab_data = st.tabs(
    ["📊 Explore", "🔮 Forecast", "🧩 Patterns & Optimization", "🗂 Data"]
)

# ----------------------------------- EDA ----------------------------------- #
with tab_eda:
    t = ec.eda_tables(df)
    window = st.select_slider("Time-series window", ["Last 7 days", "Last 30 days",
                                                     "Last 90 days", "All data"],
                              value="Last 30 days")
    n = {"Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90}.get(window)
    view = df["consumption"] if n is None else df["consumption"].iloc[-n * 24:]
    fig = px.line(view, labels={"value": "Consumption", "datetime": ""},
                  title="Energy consumption over time", color_discrete_sequence=[PALETTE[0]])
    fig.update_layout(showlegend=False)
    st.plotly_chart(style(fig), width="stretch")

    a, b = st.columns(2)
    with a:
        fig = px.bar(t["hourly"], title="Average by hour of day", color_discrete_sequence=[PALETTE[2]],
                     labels={"value": "Avg consumption", "hour": "Hour"})
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig), width="stretch")
    with b:
        d = t["daily"].copy()
        d.index = ec.DAY_NAMES
        fig = px.bar(d, title="Average by day of week", color_discrete_sequence=[PALETTE[3]],
                     labels={"value": "Avg consumption", "index": ""})
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig), width="stretch")

    a, b = st.columns(2)
    with a:
        m = t["monthly"].copy()
        m.index = [ec.MONTH_NAMES[i - 1] for i in m.index]
        fig = px.bar(m, title="Average by month", color_discrete_sequence=[PALETTE[4]],
                     labels={"value": "Avg consumption", "index": ""})
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig), width="stretch")
    with b:
        w = t["weekend"].rename(index={0: "Weekday", 1: "Weekend"})
        fig = px.bar(w, title="Weekday vs weekend", color=w.index,
                     color_discrete_sequence=PALETTE[:2], labels={"value": "Avg consumption", "index": ""})
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig), width="stretch")

    hm = t["heatmap"]
    hm.index = ec.DAY_NAMES
    fig = px.imshow(hm, aspect="auto", color_continuous_scale="Viridis",
                    labels=dict(x="Hour of day", y="", color="Avg"),
                    title="Consumption heatmap: hour × day of week")
    st.plotly_chart(style(fig, 360), width="stretch")

    fig = px.histogram(df, x="consumption", nbins=50, title="Distribution of consumption",
                       color_discrete_sequence=[PALETTE[1]])
    st.plotly_chart(style(fig, 320), width="stretch")

# --------------------------------- Forecast -------------------------------- #
with tab_fc:
    try:
        res = cached_forecast(df, model_options[model_label], horizon, epochs)
    except Exception as e:
        st.error(f"Forecasting failed: {e}")
        res = None

    if res is not None:
        st.subheader(f"{res.model_name}: held-out test performance (last 20% of data)")
        m, bm = res.metrics, res.baseline_metrics
        cols_ = st.columns(3)
        for col, key in zip(cols_, ["MAE", "RMSE", "MAPE %"]):
            col.metric(key, f"{m[key]:.3f}", f"{m[key] - bm[key]:+.3f} vs yesterday-baseline",
                       delta_color="inverse")
        st.caption("Negative delta (green) means the model beats the naive 'same hour yesterday' "
                   "baseline. Evaluation is one-step-ahead on unseen data.")

        # Actual vs predicted (last 7 days of the test set)
        tail = 7 * 24
        figa = go.Figure()
        figa.add_scatter(x=res.test_index[-tail:], y=res.test_actual[-tail:], name="Actual",
                         line=dict(color=PALETTE[0]))
        figa.add_scatter(x=res.test_index[-tail:], y=res.test_pred[-tail:], name="Predicted",
                         line=dict(color=PALETTE[1], dash="dot"))
        figa.update_layout(title="Actual vs predicted (last 7 days of test set)")
        st.plotly_chart(style(figa), width="stretch")

        st.subheader(f"Next {horizon} days")
        hist = df["consumption"].iloc[-7 * 24:]
        figf = go.Figure()
        figf.add_scatter(x=hist.index, y=hist.values, name="Historical", line=dict(color=PALETTE[0]))
        figf.add_scatter(x=res.future.index, y=res.future.values, name="Forecast",
                         line=dict(color=PALETTE[1], dash="dash"))
        figf.add_vline(x=hist.index[-1], line_color="gray", line_dash="dot")
        figf.update_layout(title="Historical (last 7 days) and forecast")
        st.plotly_chart(style(figf), width="stretch")

        daily = res.future.resample("D").mean()
        figd = px.bar(x=daily.index.strftime("%a %d %b"), y=daily.values,
                      labels={"x": "", "y": "Avg consumption"},
                      title="Daily average forecast", color_discrete_sequence=[PALETTE[2]])
        st.plotly_chart(style(figd, 320), width="stretch")

        if res.history:
            figh = go.Figure()
            figh.add_scatter(y=res.history[0], name="Train loss")
            figh.add_scatter(y=res.history[1], name="Validation loss")
            figh.update_layout(title="LSTM training history", xaxis_title="Epoch")
            st.plotly_chart(style(figh, 320), width="stretch")

        fdf = res.future.rename("forecast").reset_index()
        st.download_button("⬇ Download forecast (CSV)", fdf.to_csv(index=False).encode(),
                           "energy_forecast.csv", "text/csv")

# --------------------------- Clusters & suggestions ------------------------ #
with tab_cl:
    try:
        cr = cached_clusters(df, k)
    except Exception as e:
        st.error(f"Clustering failed: {e}")
        cr = None

    if cr is not None:
        st.caption(f"Each day is represented by its 24-hour profile and grouped with K-Means. "
                   f"Silhouette score: **{cr.silhouette:.3f}** "
                   f"(PCA explains {cr.explained.sum() * 100:.0f}% of variance).")
        a, b = st.columns(2)
        with a:
            pdf = pd.DataFrame({"PC1": cr.pca_xy[:, 0], "PC2": cr.pca_xy[:, 1],
                                "Cluster": (cr.profiles["cluster"] + 1).astype(str),
                                "Date": cr.profiles.index.astype(str)})
            fig = px.scatter(pdf, x="PC1", y="PC2", color="Cluster", hover_data=["Date"],
                             title="Daily patterns (PCA)", color_discrete_sequence=PALETTE)
            st.plotly_chart(style(fig, 400), width="stretch")
        with b:
            fig = go.Figure()
            for c, row in cr.centers.iterrows():
                fig.add_scatter(x=row.index, y=row.values, name=f"Cluster {c + 1}",
                                line=dict(color=PALETTE[c % len(PALETTE)], width=3))
            fig.update_layout(title="Average daily profile per cluster",
                              xaxis_title="Hour of day", yaxis_title="Consumption")
            st.plotly_chart(style(fig, 400), width="stretch")

        st.subheader("Optimization suggestions")
        for sug in cr.suggestions:
            with st.expander(f"Cluster {sug['cluster'] + 1}: {sug['days']} days, "
                             f"avg {sug['avg']:.3f}", expanded=sug["cluster"] == 0):
                m1, m2, m3 = st.columns(3)
                m1.metric("Peak hours", ", ".join(f"{h:02d}:00" for h in sug["peak_hours"]))
                m2.metric("Lowest hours", ", ".join(f"{h:02d}:00" for h in sug["low_hours"]))
                m3.metric("Shiftable load", f"{sug['saving']:.3f}", f"{sug['saving_pct']:.1f}% of daily use",
                          delta_color="off")
                for title, body in sug["tips"]:
                    st.markdown(f"**{title}.** {body}")

# ----------------------------------- Data ---------------------------------- #
with tab_data:
    st.write("Preprocessed hourly data (gaps interpolated):")
    st.dataframe(df.head(500), width="stretch")
    st.download_button("⬇ Download preprocessed data (CSV)", df.to_csv().encode(),
                       "preprocessed_energy_data.csv", "text/csv")
