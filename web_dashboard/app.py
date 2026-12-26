import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_pipeline.hybrid_harvest_predictor import fuse_predictions

st.set_page_config(page_title="TomatoAI Greenhouse Dashboard", layout="wide")
st.title("TomatoAI — Greenhouse Monitoring & Harvest Timing")
st.caption("Hybrid CNN (visual) + Random Forest (microclimate) decision support")

with st.sidebar:
    st.header("Station & Sensor Telemetry")
    station_id = st.number_input("Rail Station ID", min_value=0, max_value=50, value=1)
    temperature_c = st.slider("Air Temperature (°C)", min_value=5.0, max_value=45.0, value=24.5, step=0.5)
    humidity_pct = st.slider("Relative Humidity (%)", min_value=10.0, max_value=100.0, value=68.0, step=1.0)
    soil_moisture_pct = st.slider("Soil Moisture (%)", min_value=0.0, max_value=100.0, value=54.0, step=1.0)
    soil_raw = st.number_input("YL-69 Raw ADC", min_value=0, max_value=1023, value=520)

    st.header("Model Outputs (Demo / Inference)")
    cnn_label = st.selectbox(
        "CNN Prediction",
        ["ripe_tomato", "breaker_stage", "green_unripe", "late_blight", "aphid_damage"],
    )
    cnn_conf = st.slider("CNN Confidence", min_value=0.0, max_value=1.0, value=0.95, step=0.01)
    rf_label = st.selectbox(
        "Random Forest Pattern",
        ["optimal_microclimate", "humidity_stress", "drought_stress", "pest_favorable"],
    )
    rf_conf = st.slider("RF Confidence", min_value=0.0, max_value=1.0, value=0.88, step=0.01)
    cnn_weight = st.slider("CNN Fusion Weight", min_value=0.1, max_value=0.9, value=0.65, step=0.05)

decision = fuse_predictions(
    station_id=int(station_id),
    cnn_label=cnn_label,
    cnn_conf=float(cnn_conf),
    rf_label=rf_label,
    rf_conf=float(rf_conf),
    temperature_c=float(temperature_c),
    humidity_pct=float(humidity_pct),
    soil_moisture_pct=float(soil_moisture_pct),
    cnn_weight=float(cnn_weight),
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Harvest Window", decision.harvest_window)
col2.metric("Risk Score", f"{decision.risk_score:.2f}")
col3.metric("CNN Confidence", f"{decision.cnn_confidence:.2%}")
col4.metric("RF Confidence", f"{decision.rf_confidence:.2%}")

st.subheader("Recommended Field Action")
st.info(decision.recommended_action)

st.subheader("Serial / HC-06 Command Reference")
st.code("N -> Next rail station | H -> Home rail | S -> Immediate telemetry", language="text")
