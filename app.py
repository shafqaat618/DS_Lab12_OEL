from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "models.joblib"

st.set_page_config(
    page_title="PedalPulse | Bike Demand Intelligence",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --ink: #142b35;
  --muted: #68808a;
  --teal: #087f78;
  --teal2: #11a89b;
  --mint: #e7f7f3;
  --line: #e2eceb;
  --surface: #ffffff;
}
html, body, [class*="css"] {
  font-family: 'DM Sans', sans-serif;
}
.stApp {
  background:
    radial-gradient(circle at 90% 0%, rgba(17,168,155,.10), transparent 25rem),
    linear-gradient(180deg, #f5faf9 0%, #f7fafc 55%, #f4f8fa 100%);
  color: var(--ink);
}
.block-container {
  max-width: 1240px;
  padding-top: 1.7rem;
  padding-bottom: 3rem;
}
[data-testid="stSidebar"] {
  background: #102d36;
}
[data-testid="stSidebar"] * { color: #e9f5f4 !important; }
[data-testid="stSidebar"] .stMarkdown p { color: #b9d1d0 !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.15); }
.brand {
  display:flex; align-items:center; gap:12px; margin-bottom:2rem;
}
.brand-mark {
  width:44px; height:44px; border-radius:14px; display:flex;
  align-items:center; justify-content:center; font-size:23px;
  background:linear-gradient(135deg,#20c4ad,#087f78);
  box-shadow:0 8px 22px rgba(17,168,155,.28);
}
.brand-name {font-family:Manrope,sans-serif;font-weight:800;font-size:19px;letter-spacing:-.5px;}
.brand-sub {font-size:11px;color:#a9c9c7;letter-spacing:1.5px;text-transform:uppercase;}
.hero {
  position:relative; overflow:hidden; padding:30px 34px; border-radius:24px;
  background:linear-gradient(115deg,#10333d 0%,#14545a 60%,#087f78 100%);
  color:white; box-shadow:0 16px 40px rgba(16,65,72,.16);
  margin-bottom:22px;
}
.hero:after {
  content:""; position:absolute; width:280px;height:280px;border-radius:50%;
  border:1px solid rgba(255,255,255,.12);right:-55px;top:-120px;
  box-shadow:0 0 0 30px rgba(255,255,255,.035),0 0 0 65px rgba(255,255,255,.025);
}
.eyebrow {font-size:11px;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:#9be6dc;margin-bottom:10px;}
.hero h1 {font-family:Manrope,sans-serif;font-size:clamp(30px,4vw,43px);line-height:1.12;letter-spacing:-1.5px;margin:0 0 12px;color:white;}
.hero p {font-size:15px;line-height:1.65;color:#d1e9e6;max-width:690px;margin:0;}
.hero-pill {
 display:inline-flex;align-items:center;gap:7px;margin-top:20px;padding:8px 13px;
 border-radius:30px;background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.17);
 color:#eafffb;font-size:12px;font-weight:600;
}
.section-kicker {color:#0b9187;font-size:11px;font-weight:800;letter-spacing:1.7px;text-transform:uppercase;margin:8px 0 5px;}
.section-title {font-family:Manrope,sans-serif;font-size:22px;font-weight:800;letter-spacing:-.6px;color:#163640;margin:0 0 4px;}
.section-help {font-size:13px;color:#71868d;margin-bottom:16px;}
.panel {
 background:white;border:1px solid var(--line);border-radius:19px;padding:20px 22px;
 box-shadow:0 7px 22px rgba(23,66,72,.045); margin-bottom:16px;
}
.metric-card {
 background:white;border:1px solid var(--line);border-radius:18px;padding:18px 20px;
 box-shadow:0 7px 22px rgba(23,66,72,.045);height:100%;
}
.metric-label {font-size:11px;color:#72878e;font-weight:800;letter-spacing:1.2px;text-transform:uppercase;}
.metric-value {font-family:Manrope,sans-serif;font-size:29px;font-weight:800;color:#163640;letter-spacing:-1px;margin:7px 0 2px;}
.metric-note {font-size:12px;color:#82949a;}
.result-good {
 border:1px solid #bde9d8;background:linear-gradient(135deg,#effbf5,#e5f7ef);
 border-radius:18px;padding:19px 21px;color:#176747;
}
.result-alert {
 border:1px solid #f3d2a7;background:linear-gradient(135deg,#fff8ed,#fff0dc);
 border-radius:18px;padding:19px 21px;color:#92551a;
}
.result-title {font-family:Manrope,sans-serif;font-size:18px;font-weight:800;margin-bottom:5px;}
.result-copy {font-size:13px;line-height:1.55;}
div[data-testid="stForm"] {
 background:white;border:1px solid var(--line);border-radius:20px;padding:22px 24px;
 box-shadow:0 7px 22px rgba(23,66,72,.045);
}
div[data-testid="stForm"] label {font-size:12px;font-weight:700;color:#38545d;}
.stButton>button, div[data-testid="stFormSubmitButton"] button {
 background:linear-gradient(100deg,#087f78,#10a99b);color:white;border:0;border-radius:12px;
 padding:.72rem 1.4rem;font-weight:800;box-shadow:0 8px 18px rgba(8,127,120,.18);
 transition:all .2s ease;
}
.stButton>button:hover, div[data-testid="stFormSubmitButton"] button:hover {
 background:linear-gradient(100deg,#066b66,#078f85);color:white;transform:translateY(-1px);
}
div[data-testid="stAlert"] {border-radius:14px;}
hr {border-color:#e3eceb;}
.footer {
 text-align:center;color:#8ba0a5;font-size:11px;padding:25px 0 0;
}
div[data-testid="stMetric"] {background:transparent;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

artifact = load_artifact()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("""
    <div class="brand">
      <div class="brand-mark">🚲</div>
      <div><div class="brand-name">PedalPulse</div><div class="brand-sub">Demand intelligence</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("### Control centre")
    st.markdown("Use this tool to estimate hourly rentals and check whether demand may reach the fleet capacity.")
    st.divider()
    st.markdown("**CAPACITY THRESHOLD**")
    st.markdown("<div style='font-size:34px;font-weight:800;font-family:Manrope;color:#8be2d6'>100</div><div style='font-size:12px;color:#b9d1d0'>rentals per hour</div>", unsafe_allow_html=True)
    st.divider()
    st.markdown("**HOW IT WORKS**")
    st.markdown("1. Enter time and weather conditions")
    st.markdown("2. Generate the rental estimate")
    st.markdown("3. Review the independent capacity alert")
    st.divider()
    st.caption("CS-402L · Data Science Lab · Lab 12")

# ---------- Main header ----------
st.markdown("""
<div class="hero">
  <div class="eyebrow">Smart mobility · Forecasting workspace</div>
  <h1>Know the demand.<br>Be ready to roll.</h1>
  <p>Forecast hourly bicycle rentals and get an independent capacity warning.
     Designed to help rental operators plan fleet availability with more confidence.</p>
  <div class="hero-pill">✦ &nbsp; Regression estimate + classification alert</div>
</div>
""", unsafe_allow_html=True)

if artifact is None:
    st.error("Trained models were not found. Open the project folder in VS Code and run `python train_model.py` first.")
    st.stop()

left, right = st.columns([1.35, 0.85], gap="large")
with left:
    st.markdown('<div class="section-kicker">01 / Input conditions</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Set your forecast scenario</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-help">Choose the hour, calendar details and weather conditions for the rental period.</div>', unsafe_allow_html=True)

    with st.form("prediction_form", clear_on_submit=False):
        st.markdown("**📅 Time & calendar**")
        c1, c2, c3 = st.columns(3)
        with c1:
            season = st.selectbox("Season", [1, 2, 3, 4], index=1, format_func=lambda x: {1:"Spring",2:"Summer",3:"Fall",4:"Winter"}[x])
            year = st.selectbox("Year", [0, 1], index=1, format_func=lambda x: {0:"2011",1:"2012"}[x])
        with c2:
            month = st.number_input("Month", min_value=1, max_value=12, value=6, step=1)
            hour = st.number_input("Hour (0–23)", min_value=0, max_value=23, value=8, step=1)
        with c3:
            weekday = st.number_input("Weekday (0=Sun)", min_value=0, max_value=6, value=2, step=1)
            holiday = st.selectbox("Holiday", [0, 1], format_func=lambda x: "Yes" if x else "No")
        workingday = st.selectbox("Working day", [0, 1], index=1, format_func=lambda x: "Yes" if x else "No")

        st.markdown("---")
        st.markdown("**🌤️ Weather conditions**")
        w1, w2 = st.columns(2)
        with w1:
            weathersit = st.selectbox("Weather situation", [1, 2, 3, 4], format_func=lambda x: {1:"Clear / partly cloudy",2:"Misty / cloudy",3:"Light rain or snow",4:"Heavy rain or snow"}[x])
            temp = st.slider("Temperature (normalized)", 0.0, 1.0, 0.50, 0.01)
            atemp = st.slider("Feels-like temperature", 0.0, 1.0, 0.48, 0.01)
        with w2:
            hum = st.slider("Humidity (normalized)", 0.0, 1.0, 0.60, 0.01)
            windspeed = st.slider("Wind speed (normalized)", 0.0, 1.0, 0.20, 0.01)
            st.markdown("<div style='font-size:11px;color:#82949a;padding-top:8px'>Weather values use the normalized scale provided in the UCI dataset (0–1).</div>", unsafe_allow_html=True)

        submitted = st.form_submit_button("✦  Generate demand forecast", use_container_width=True)

with right:
    st.markdown('<div class="section-kicker">02 / Decision guide</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">What to look for</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="panel">
      <div style="font-size:24px;margin-bottom:8px">📈</div>
      <div style="font-weight:800;color:#183943;margin-bottom:5px">Rental estimate</div>
      <div style="font-size:13px;color:#71868d;line-height:1.6">A numeric prediction of expected bicycle rentals in one hour, produced by Linear Regression.</div>
    </div>
    <div class="panel">
      <div style="font-size:24px;margin-bottom:8px">🚦</div>
      <div style="font-weight:800;color:#183943;margin-bottom:5px">Capacity alert</div>
      <div style="font-size:13px;color:#71868d;line-height:1.6">A separate classifier decision indicating whether demand may reach 100 rentals per hour.</div>
    </div>
    <div class="panel" style="background:#eff8f7;border-color:#d5ebe7">
      <div style="font-size:12px;font-weight:800;letter-spacing:1px;color:#087f78;margin-bottom:7px">PLANNING NOTE</div>
      <div style="font-size:13px;color:#45656b;line-height:1.6">A missed capacity shortage may be more costly than preparing extra bicycles. Always verify forecasts against live bookings.</div>
    </div>
    """, unsafe_allow_html=True)

# ---------- Prediction output ----------
if submitted:
    values = {
        "season": season, "yr": year, "mnth": month, "hr": hour,
        "holiday": holiday, "weekday": weekday, "workingday": workingday,
        "weathersit": weathersit, "temp": temp, "atemp": atemp,
        "hum": hum, "windspeed": windspeed
    }
    row = pd.DataFrame([[values[name] for name in artifact["features"]]],
                       columns=artifact["features"])
    estimate = float(artifact["regression_pipeline"].predict(row)[0])
    alert = int(artifact["classification_pipeline"].predict(row)[0])

    st.markdown("---")
    st.markdown('<div class="section-kicker">03 / Forecast results</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Your demand outlook</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-help">Both outputs are generated from the same input scenario, using two separately trained models.</div>', unsafe_allow_html=True)

    m1, m2, m3 = st.columns([1, 1, 1])
    with m1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Expected rentals</div>
          <div class="metric-value">{estimate:.1f}</div>
          <div class="metric-note">bicycles per hour · Linear Regression</div>
        </div>""", unsafe_allow_html=True)
    with m2:
        if alert:
            st.markdown("""
            <div class="metric-card" style="border-color:#f1d5b2">
              <div class="metric-label">Capacity decision</div>
              <div class="metric-value" style="color:#b66a1d">ALERT</div>
              <div class="metric-note">At or above 100 · classifier output</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="metric-card" style="border-color:#c7e9d9">
              <div class="metric-label">Capacity decision</div>
              <div class="metric-value" style="color:#16815d">CLEAR</div>
              <div class="metric-note">Below 100 · classifier output</div>
            </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Capacity threshold</div>
          <div class="metric-value">100</div>
          <div class="metric-note">rentals per hour</div>
        </div>""", unsafe_allow_html=True)

    if alert:
        st.markdown("""
        <div class="result-alert" style="margin-top:16px">
          <div class="result-title">⚠ Prepare for higher demand</div>
          <div class="result-copy">The selected classifier predicts that hourly demand may reach or exceed the 100-rental capacity threshold. Review fleet availability and consider arranging additional bicycles.</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-good" style="margin-top:16px">
          <div class="result-title">✓ No capacity alert predicted</div>
          <div class="result-copy">The selected classifier predicts demand will remain below the 100-rental threshold. Continue normal monitoring and verify against live bookings.</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption(f"Models used · Regression: Linear Regression  |  Classification: {artifact['classifier_name']}")
    if (estimate >= artifact["cutoff"]) != bool(alert):
        st.warning("The estimate and alert do not agree. This can happen because regression estimates a quantity while the classifier learns a separate threshold decision. Keep both results visible and check current bookings and actual bicycle availability before acting.")
    with st.expander("View technical details and input values"):
        st.dataframe(row, use_container_width=True, hide_index=True)
        st.write("Raw regression prediction:", estimate)
        st.write("Raw classifier output:", alert)
        st.write("Classifier labels:", artifact["class_labels"])

st.markdown("""
<div class="footer">
  PEDALPULSE · CS-402L DATA SCIENCE LAB · LAB 12<br>
  Decision-support prototype — historical data predictions are not a guarantee of future demand.
</div>
""", unsafe_allow_html=True)
