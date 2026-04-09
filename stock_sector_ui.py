#!/usr/bin/env python3
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from stock_sector_demo import run_demo


st.set_page_config(page_title="Stock Sector Predictor", layout="wide")
st.title("Stock Sector Predictor UI")
st.caption("Two modes: Normal (daily research) and Realtime (intraday latest signals)")

output_root = Path("outputs")
output_root.mkdir(parents=True, exist_ok=True)

mode = st.radio("Mode", ["Normal", "Realtime"], horizontal=True)

with st.sidebar:
    st.header("Run Settings")
    horizon = st.number_input("Horizon bars", min_value=1, max_value=20, value=5, step=1)
    enable_tuning = st.checkbox("Enable GB tuning", value=(mode == "Normal"))
    tuning_iter = st.slider("Tuning iterations", min_value=5, max_value=40, value=20, step=1)
    run_button = st.button("Run Model", type="primary")

if mode == "Normal":
    st.subheader("Normal Mode - Daily dataset")
    c1, c2 = st.columns(2)
    with c1:
        start_date = st.date_input("Start date", value=pd.to_datetime("2018-01-01"))
    with c2:
        end_date = st.date_input("End date", value=pd.Timestamp.today().date())

    run_kwargs = dict(
        start=str(start_date),
        end=str(end_date),
        output_dir=output_root,
        horizon_days=int(horizon),
        interval="1d",
        period=None,
        do_tuning=enable_tuning,
        tuning_iter=int(tuning_iter),
    )
else:
    st.subheader("Realtime Mode - Intraday latest bars")
    c1, c2 = st.columns(2)
    with c1:
        interval = st.selectbox("Interval", ["15m", "30m", "1h", "1d"], index=2)
    with c2:
        period = st.selectbox("Lookback period", ["30d", "60d", "90d", "180d", "730d"], index=1)
    st.info(
        "Realtime mode uses latest Yahoo intraday bars and writes current sector signals to "
        "`outputs/latest_signals.csv`."
    )
    st.markdown("### Auto Refresh")
    auto_refresh = st.checkbox("Enable auto refresh", value=True)
    refresh_seconds = st.slider("Refresh every (seconds)", min_value=30, max_value=900, value=300, step=30)
    auto_run = st.checkbox("Auto-run model each refresh", value=True)
    if auto_refresh:
        refresh_count = st_autorefresh(
            interval=int(refresh_seconds * 1000), key="realtime-autorefresh"
        )
        st.caption(f"Auto refresh count: {refresh_count}")
    else:
        auto_run = False
    run_kwargs = dict(
        start=None,
        end=None,
        output_dir=output_root,
        horizon_days=int(horizon),
        interval=interval,
        period=period,
        do_tuning=enable_tuning,
        tuning_iter=int(tuning_iter),
    )

should_run = run_button or (mode == "Realtime" and auto_run)
if should_run:
    with st.spinner("Running data pipeline and model evaluation..."):
        run_demo(**run_kwargs)
    if run_button:
        st.success("Run completed.")


def load_csv(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


comparison_df = load_csv(output_root / "model_comparison.csv")
fi_df = load_csv(output_root / "gb_feature_importance.csv")
signals_df = load_csv(output_root / "latest_signals.csv")

left, right = st.columns([1.2, 1])

with left:
    st.subheader("Model Comparison")
    if comparison_df.empty:
        st.warning("No comparison file yet. Click Run Model.")
    else:
        st.dataframe(comparison_df, use_container_width=True)
        chart_df = comparison_df.sort_values("accuracy", ascending=True)
        st.bar_chart(chart_df.set_index("model")[["accuracy"]], use_container_width=True)

with right:
    st.subheader("Latest Signals")
    if signals_df.empty:
        st.warning("No latest signals yet. Run Realtime mode.")
    else:
        st.dataframe(signals_df, use_container_width=True)

st.subheader("Top GB Features")
if fi_df.empty:
    st.warning("No feature importance file yet. Click Run Model.")
else:
    top_fi = fi_df.sort_values("importance", ascending=False).head(15).set_index("feature")
    st.bar_chart(top_fi[["importance"]], use_container_width=True)
