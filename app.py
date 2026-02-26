import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="AI Microgrid Fault Detection",
    page_icon="⚡",
    layout="wide"
)

# ---------------- HEADER ---------------- #
st.markdown("""
    <h1 style='text-align: center; color: #1f77b4;'>
    ⚡ AI-Based Microgrid Fault Detection
    </h1>
    <p style='text-align: center; font-size:18px;'>
    Real-Time Grid Monitoring Dashboard
    </p>
""", unsafe_allow_html=True)

st.markdown("---")

# ---------------- LOAD MODELS ---------------- #
rf_model = joblib.load("models/rf_model.pkl")
iso_model = joblib.load("models/iso_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# ---------------- SIDEBAR ---------------- #
st.sidebar.header("🔌 PMU Input Parameters")

Va = st.sidebar.number_input("Voltage A (V)", value=230.0)
Vb = st.sidebar.number_input("Voltage B (V)", value=230.0)
Vc = st.sidebar.number_input("Voltage C (V)", value=230.0)
Ia = st.sidebar.number_input("Current A (A)", value=10.0)
Ib = st.sidebar.number_input("Current B (A)", value=10.0)
Ic = st.sidebar.number_input("Current C (A)", value=10.0)

st.sidebar.markdown("---")
st.sidebar.write("Developed for Smart Grid Monitoring")

# ---------------- MAIN AREA ---------------- #

if st.button("🚀 Run Prediction"):

    input_data = np.array([[Va, Vb, Vc, Ia, Ib, Ic]])
    input_scaled = scaler.transform(input_data)

    anomaly = iso_model.predict(input_scaled)
    fault = rf_model.predict(input_scaled)
    probabilities = rf_model.predict_proba(input_scaled)[0]

    col1, col2, col3 = st.columns(3)

    # Prediction
    col1.metric("Predicted Fault", fault[0])

    # Confidence
    confidence = round(np.max(probabilities) * 100, 2)
    col2.metric("Confidence", f"{confidence}%")

    # Anomaly Status
    if anomaly[0] == -1:
        col3.error("⚠️ Anomaly Detected")
    else:
        col3.success("System Normal")

    st.markdown("---")

    # Probability Chart
    st.subheader("📊 Prediction Probability Distribution")

    fig = plt.figure()
    plt.bar(range(len(probabilities)), probabilities)
    plt.xlabel("Fault Class Index")
    plt.ylabel("Probability")
    plt.title("Random Forest Confidence Scores")
    st.pyplot(fig)

else:
    st.info("Enter values in the sidebar and click 'Run Prediction'")

st.markdown("---")
st.markdown(
    "<center>AI Microgrid Monitoring System | 2026</center>",
    unsafe_allow_html=True
)