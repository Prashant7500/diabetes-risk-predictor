import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="wide",
)

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "model.joblib"

FEATURE_COLS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
ZERO_INVALID_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

PRESETS = {
    "Low Risk Sample": {
        "Pregnancies": 1,
        "Glucose": 92.0,
        "BloodPressure": 70.0,
        "SkinThickness": 20.0,
        "Insulin": 75.0,
        "BMI": 22.4,
        "DiabetesPedigreeFunction": 0.250,
        "Age": 26,
    },
    "Borderline Sample": {
        "Pregnancies": 2,
        "Glucose": 128.0,
        "BloodPressure": 78.0,
        "SkinThickness": 28.0,
        "Insulin": 110.0,
        "BMI": 27.6,
        "DiabetesPedigreeFunction": 0.520,
        "Age": 36,
    },
    "High Risk Sample": {
        "Pregnancies": 5,
        "Glucose": 182.0,
        "BloodPressure": 88.0,
        "SkinThickness": 35.0,
        "Insulin": 160.0,
        "BMI": 34.8,
        "DiabetesPedigreeFunction": 0.850,
        "Age": 52,
    },
}

DEFAULT_VALUES = {
    "Pregnancies": 2,
    "Glucose": 140.0,
    "BloodPressure": 72.0,
    "SkinThickness": 25.0,
    "Insulin": 80.0,
    "BMI": 32.0,
    "DiabetesPedigreeFunction": 0.450,
    "Age": 35,
}

for key, val in DEFAULT_VALUES.items():
    st.session_state.setdefault(key, val)


def apply_preset(preset_name: str) -> None:
    preset = PRESETS.get(preset_name)
    if preset:
        for k, v in preset.items():
            st.session_state[k] = v


@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)


def get_positive_probability(model, X_input: pd.DataFrame) -> float:
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_input)[0]
        classes = list(getattr(model, "classes_", [0, 1]))
        pos_idx = classes.index(1) if 1 in classes else -1
        return float(probs[pos_idx])
    return float(model.predict(X_input)[0])


def build_gauge(prob_pct: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 36}},
            title={"text": "Estimated Risk Score", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": "#38bdf8"},
                "steps": [
                    {"range": [0, 35], "color": "#14532d"},
                    {"range": [35, 60], "color": "#713f12"},
                    {"range": [60, 100], "color": "#7f1d1d"},
                ],
                "threshold": {
                    "line": {"color": "#f8fafc", "width": 3},
                    "thickness": 0.8,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
    )
    return fig


def build_comparison_chart(raw_inputs: dict) -> go.Figure:
    metrics = ["Glucose", "BloodPressure", "BMI", "Age"]
    user_vals = [raw_inputs[m] for m in metrics]
    ref_vals = [99.0, 80.0, 24.9, 35.0]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Your Input", x=metrics, y=user_vals, marker_color="#f97316"))
    fig.add_trace(go.Bar(name="Reference Benchmark", x=metrics, y=ref_vals, marker_color="#334155"))
    fig.update_layout(
        barmode="group",
        height=280,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        legend=dict(orientation="h", y=1.15),
    )
    return fig


with st.sidebar:
    st.header("Quick Presets")
    st.caption("Load sample patient profiles to test the UI.")
    for name in PRESETS:
        st.button(name, use_container_width=True, on_click=apply_preset, args=(name,))

    st.divider()
    st.subheader("Pipeline Info")
    st.write("• `0` in clinical fields is converted to `NaN` before inference")
    st.write("• Imputation, scaling, and model live inside `artifacts/model.joblib`")
    st.caption("Educational ML demo only. Not medical advice.")
    st.divider()
    st.caption("Built by **Prashant** • B.Tech AI & DS • SLIET")
    st.markdown("[GitHub](https://github.com/prashant7500)")

st.title("Diabetes Risk Predictor")
st.caption("Educational ML demo built with a scikit-learn Pipeline. Not medical advice.")

model = load_model(MODEL_PATH)
if model is None:
    st.error(f"Model not found at `{MODEL_PATH}`. Run your training notebook first to export it.")
    st.stop()

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, step=1, key="Pregnancies")
        glucose = st.number_input("Glucose (0 if unknown)", min_value=0.0, max_value=300.0, step=1.0, key="Glucose")
        blood_pressure = st.number_input("Blood Pressure (0 if unknown)", min_value=0.0, max_value=200.0, step=1.0, key="BloodPressure")
        skin_thickness = st.number_input("Skin Thickness (0 if unknown)", min_value=0.0, max_value=120.0, step=1.0, key="SkinThickness")
    with col2:
        insulin = st.number_input("Insulin (0 if unknown)", min_value=0.0, max_value=900.0, step=1.0, key="Insulin")
        bmi = st.number_input("BMI (0 if unknown)", min_value=0.0, max_value=80.0, step=0.1, key="BMI")
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, step=0.01, format="%.3f", key="DiabetesPedigreeFunction")
        age = st.number_input("Age (In Years)", min_value=1, max_value=120, step=1, key="Age")

    submitted = st.form_submit_button("Predict Risk", type="primary")

if submitted:
    raw_inputs = {
        "Pregnancies": int(pregnancies),
        "Glucose": float(glucose),
        "BloodPressure": float(blood_pressure),
        "SkinThickness": float(skin_thickness),
        "Insulin": float(insulin),
        "BMI": float(bmi),
        "DiabetesPedigreeFunction": float(dpf),
        "Age": int(age),
    }

    row = pd.DataFrame([[raw_inputs[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)
    row[ZERO_INVALID_COLS] = row[ZERO_INVALID_COLS].replace(0, np.nan)

    pred = int(model.predict(row)[0])
    prob = get_positive_probability(model, row)

    st.session_state["last_result"] = {
        "raw_inputs": raw_inputs,
        "processed_row": row,
        "pred": pred,
        "prob": prob,
    }

if "last_result" in st.session_state:
    result = st.session_state["last_result"]
    raw_inputs = result["raw_inputs"]
    row = result["processed_row"]
    pred = result["pred"]
    prob = result["prob"]
    prob_pct = prob*100

    if prob < 0.35:
        tier, banner_fn = "Low Risk", st.success
    elif prob < 0.60:
        tier, banner_fn = "Moderate Risk", st.warning
    else:
        tier, banner_fn = "High Risk", st.error

    st.divider()
    banner_fn(f"{tier} — Estimated probability: {prob_pct:.2f}%")

    m1, m2, m3 = st.columns(3)
    m1.metric("Diabetes Probability", f"{prob_pct:.1f}%")
    m2.metric("Risk Tier", tier)
    m3.metric("Predicted Class", f"{pred} (0.50 cutoff)")

    g_col, c_col = st.columns([1, 1.2])
    with g_col:
        st.plotly_chart(build_gauge(prob_pct), use_container_width=True)
    with c_col:
        st.plotly_chart(build_comparison_chart(raw_inputs), use_container_width=True)

    with st.expander("View Processed Feature Payload (0 -> NaN applied)"):
        st.dataframe(row, use_container_width=True, hide_index=True)

    report_payload = {
        "predicted_class": pred,
        "risk_tier": tier,
        "estimated_probability_pct": round(prob_pct, 2),
        "reference_cutoff_pct": 50.0,
        "inputs": raw_inputs,
    }

    report_df = pd.DataFrame([raw_inputs])
    report_df["PredictedClass"] = pred
    report_df["RiskTier"] = tier
    report_df["EstimatedProbabilityPct"] = round(prob_pct, 2)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="⬇️ Download Report (JSON)",
            data=json.dumps(report_payload, indent=2),
            file_name="diabetes_risk_report.json",
            mime="application/json",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="⬇️ Download Report (CSV)",
            data=report_df.to_csv(index=False),
            file_name="diabetes_risk_report.csv",
            mime="text/csv",
            use_container_width=True,
        )