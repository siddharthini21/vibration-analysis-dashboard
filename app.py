import streamlit as st
import pandas as pd
import numpy as np
import os

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Vibration Analysis",
    layout="wide"
)

# ================= CSS =================
st.markdown("""
<style>
.metric-box {
    padding: 20px;
    border-radius: 12px;
    color: white;
    text-align: center;
    font-size: 18px;
}
.green {background-color:#2ecc71;}
.blue {background-color:#3498db;}
.orange {background-color:#f39c12;}
.red {background-color:#e74c3c;}
.purple {background-color:#9b59b6;}
</style>
""", unsafe_allow_html=True)

# ================= SIDEBAR =================
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Dashboard"])

# ================= DATA FOLDER =================
BASE_DIR = os.getcwd()
DATA_FOLDER = os.path.join(BASE_DIR, "Vibration")

# ================= HOME PAGE =================
if page == "Home":
    st.title("🛠 Vibration Analysis Dashboard")
    st.subheader("Machine Health Monitoring System")

    st.markdown("""
    ### What this dashboard does
    - Reads vibration time-series data
    - Computes RMS, Peak, Mean
    - Performs FFT analysis
    - Estimates RPM
    - Visualizes signal & frequency spectrum
    """)

    st.info("👉 Use the sidebar to open Dashboard")

# ================= DASHBOARD PAGE =================
if page == "Dashboard":

    st.title("📊 Vibration Signal Dashboard")

    if not os.path.exists(DATA_FOLDER):
        st.error("Vibration folder not found")
        st.stop()

    files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".xlsx")]

    if not files:
        st.warning("No Excel files found")
        st.stop()

    selected_file = st.selectbox("Select Dataset", files)
    file_path = os.path.join(DATA_FOLDER, selected_file)

    # ---------- READ DATA ----------
    df = pd.read_excel(file_path)
    df = df.dropna()

    if df.shape[1] < 2:
        st.error("Dataset must contain timestamp & vibration columns")
        st.stop()

    # ---------- TIMESTAMP ----------
    time_col = pd.to_datetime(df.iloc[:, 0])
    time_sec = (time_col - time_col.iloc[0]).dt.total_seconds().values

    vibration = df.iloc[:, 1].astype(float).values

    if len(vibration) < 10:
        st.error("Not enough data points")
        st.stop()

    dt = np.mean(np.diff(time_sec))

    # ---------- BASIC METRICS ----------
    rms = np.sqrt(np.mean(vibration ** 2))
    peak = np.max(np.abs(vibration))
    mean_val = np.mean(vibration)

    # ---------- FFT ----------
    fft_vals = np.abs(np.fft.fft(vibration))
    freqs = np.fft.fftfreq(len(vibration), d=dt)

    pos = freqs > 0
    freqs = freqs[pos]
    fft_vals = fft_vals[pos]

    # Top 3 frequencies
    idx = np.argsort(fft_vals)[-3:][::-1]
    top_freqs = freqs[idx]
    top_amps = fft_vals[idx]

    dominant_freq = top_freqs[0]
    rpm = dominant_freq * 60

    # ---------- METRIC BOXES ----------
    c1, c2, c3, c4, c5 = st.columns(5)

    c1.markdown(f"<div class='metric-box blue'>RMS<br>{rms:.4f}</div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric-box green'>Peak<br>{peak:.4f}</div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric-box purple'>Mean<br>{mean_val:.4f}</div>", unsafe_allow_html=True)
    c4.markdown(f"<div class='metric-box orange'>Freq (Hz)<br>{dominant_freq:.2f}</div>", unsafe_allow_html=True)
    c5.markdown(f"<div class='metric-box red'>RPM<br>{rpm:.0f}</div>", unsafe_allow_html=True)

    # ---------- MACHINE STATUS ----------
    if rms < 0.01:
        status = "NORMAL"
        color = "green"
    elif rms < 0.05:
        status = "WARNING"
        color = "orange"
    else:
        status = "CRITICAL"
        color = "red"

    st.markdown(
        f"<h3 style='color:{color}'>Machine Status: {status}</h3>",
        unsafe_allow_html=True
    )

    # ---------- PLOTS ----------
    st.subheader("Time Domain Signal")
    st.line_chart(pd.DataFrame({"Vibration": vibration}, index=time_sec))

    st.subheader("Frequency Spectrum")
    freq_df = pd.DataFrame({
        "Frequency (Hz)": freqs,
        "Amplitude": fft_vals
    })
    st.line_chart(freq_df.set_index("Frequency (Hz)"))

    # ---------- TOP FREQUENCIES ----------
    st.subheader("Dominant Frequencies")
    table_df = pd.DataFrame({
        "Frequency (Hz)": top_freqs,
        "Amplitude": top_amps,
        "RPM": top_freqs * 60
    })
    st.table(table_df)
