import joblib
import pandas as pd
import streamlit as st

from train import explain, make_features

st.title("Machine failure predictor")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


bundle = load_model()
kind = st.selectbox("Product quality type", ["L", "M", "H"])
row = {
    "Type": kind,
    "Air temperature": st.slider("Air temperature (K)", 295.0, 305.0, 300.0, 0.1),
    "Process temperature": st.slider("Process temperature (K)", 305.0, 314.0, 310.0, 0.1),
    "Rotational speed": st.slider("Rotational speed (rpm)", 1100, 2900, 1500),
    "Torque": st.slider("Torque (Nm)", 3.0, 77.0, 40.0, 0.5),
    "Tool wear": st.slider("Tool wear (minutes)", 0, 260, 100),
}
X = make_features(pd.DataFrame([row]))
risk = bundle["model"].predict_proba(X)[0, 1]

st.metric("Failure risk score", f"{risk:.0%}")
if risk >= bundle["threshold"]:
    st.error("Alert: inspect this machine.")
else:
    st.success("No alert.")
st.caption(f"Model: {bundle['name']}. Alert threshold: {bundle['threshold']:.0%}. "
           "The score is not a calibrated probability.")

st.subheader("What pushed the score up or down")
effects = pd.Series(explain(bundle, X)[0], index=X.columns).sort_values()
st.bar_chart(effects, horizontal=True)
