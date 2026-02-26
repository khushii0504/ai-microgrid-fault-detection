import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI Microgrid Fault Detection", layout="wide")

st.title("⚡ AI-Based Early Fault Detection in Rural Microgrids")

st.markdown("Real-time anomaly detection, fault classification and forecasting using PMU data.")

# Load models
rf_model = joblib.load("models/rf_model.pkl")
iso_model = joblib.load("models/iso_model.pkl")
scaler = joblib.load("models/scaler.pkl")
lstm_model = load_model("models/lstm_model.h5")

st.sidebar.header("Enter PMU Sensor Values")

Va = st.sidebar.number_input("Voltage A", value=230.0)
Vb = st.sidebar.number_input("Voltage B", value=230.0)
Vc = st.sidebar.number_input("Voltage C", value=230.0)
Ia = st.sidebar.number_input("Current A", value=5.0)
Ib = st.sidebar.number_input("Current B", value=5.0)
Ic = st.sidebar.number_input("Current C", value=5.0)

input_data = np.array([[Va, Vb, Vc, Ia, Ib, Ic]])
input_scaled = scaler.transform(input_data)

if st.button("Run Prediction"):

    col1, col2 = st.columns(2)

    # Isolation Forest
    anomaly = iso_model.predict(input_scaled)

    # Random Forest
    rf_pred = rf_model.predict(input_scaled)[0]
    rf_prob = rf_model.predict_proba(input_scaled)[0]

    # LSTM forecast
    lstm_input = np.repeat(input_scaled.reshape(1,1,-1), 10, axis=1)
    lstm_pred = lstm_model.predict(lstm_input)
    lstm_class = np.argmax(lstm_pred)

    with col1:
        st.subheader("🔍 Anomaly Detection")
        if anomaly[0] == -1:
            st.error("⚠️ Grid Instability Detected")
        else:
            st.success("System Operating Normally")

        st.subheader("🌲 Random Forest Classification")
        st.write("Predicted Fault Type:", rf_pred)

        fig = plt.figure()
        plt.bar(range(len(rf_prob)), rf_prob)
        plt.title("Prediction Probabilities")
        st.pyplot(fig)

    with col2:
        st.subheader("🔮 LSTM Forecast")
        st.write("Predicted Future Fault Class:", lstm_class)