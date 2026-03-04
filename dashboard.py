import os
import json
import pandas as pd
import streamlit as st

from streamlit_autorefresh import st_autorefresh

RAW_CSV = "data/wingo_30s_data.csv"
LOG_CSV = "data/predictions_log.csv"
LATEST_PRED = "data/latest_prediction.json"

st.set_page_config(page_title="WinGo AI Dashboard", layout="wide")
st.title("🎰 WinGo AI Dashboard (Live Predictions)")

# Auto refresh every 1 second
st_autorefresh(interval=1000, key="refresh")

# =========================
# LIVE NEXT PREDICTION
# =========================
st.subheader("🔮 Next Prediction (Live)")

if os.path.exists(LATEST_PRED):
    with open(LATEST_PRED, "r", encoding="utf-8") as f:
        payload = json.load(f)

    left, right = st.columns([1, 1])

    with left:
        st.markdown("### ✅ Last Actual Result")
        st.write("**Time (UTC):**", payload.get("timestamp_utc", ""))
        la = payload.get("last_actual", {})
        st.write("**Issue:**", la.get("issueNumber"))
        st.write("**Number:**", la.get("number"))
        st.write("**Color:**", la.get("color"))

    with right:
        st.markdown("### 🔮 Next Predicted Output")
        np = payload.get("next_prediction", {})
        c1, c2, c3 = st.columns(3)
        c1.metric("Number", np.get("number"))
        c2.metric("Color", np.get("color"))
        c3.metric("Big/Small", np.get("big_small"))

        st.markdown("### 📊 Confidence")
        st.progress(min(max(float(np.get("conf_number_top1", 0.0)), 0.0), 1.0))
        st.caption(f"Number confidence (top-1): {float(np.get('conf_number_top1', 0.0)):.2f}")

        st.progress(min(max(float(np.get("conf_color_top1", 0.0)), 0.0), 1.0))
        st.caption(f"Color confidence (top-1): {float(np.get('conf_color_top1', 0.0)):.2f}")

        prob_big = float(np.get("prob_big", 0.5))
        st.progress(min(max(prob_big, 0.0), 1.0))
        st.caption(f"Probability BIG: {prob_big:.2f}")

else:
    st.warning("No live prediction found yet. Run: python realtime_ai.py")

st.divider()

# =========================
# LATEST DATA
# =========================
st.subheader("📥 Latest Collected Data")
if os.path.exists(RAW_CSV):
    df = pd.read_csv(RAW_CSV)
    df["issueNumber"] = df["issueNumber"].astype(int)
    df = df.sort_values("issueNumber", ascending=False)
    st.dataframe(df.head(20), use_container_width=True)
else:
    st.info("No data yet. Run realtime_ai.py first.")

st.divider()

# =========================
# PERFORMANCE
# =========================
st.subheader("📈 Model Performance (Hit Rates)")
if os.path.exists(LOG_CSV):
    log = pd.read_csv(LOG_CSV)
    if len(log) > 0:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Samples", len(log))
        c2.metric("Number hit-rate", f"{log['hit_number'].mean():.2%}")
        c3.metric("Color hit-rate", f"{log['hit_color'].mean():.2%}")
        c4.metric("Big/Small hit-rate", f"{log['hit_big_small'].mean():.2%}")

        st.markdown("### Recent predictions")
        st.dataframe(log.tail(30), use_container_width=True)
    else:
        st.info("Log file is empty (no predictions yet).")
else:
    st.info("No predictions_log.csv yet.")
