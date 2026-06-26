import streamlit as st
import numpy as np
import joblib
import json
import os
import pandas as pd

st.set_page_config(page_title="Delhi Weather Predictor", page_icon="🌡️", layout="centered")

BASE = os.path.dirname(__file__)

@st.cache_resource
def load_artifacts():
    model  = joblib.load(os.path.join(BASE, "best_model.pkl"))
    scaler = joblib.load(os.path.join(BASE, "scaler.pkl"))
    with open(os.path.join(BASE, "model_meta.json")) as f:
        meta = json.load(f)
    return model, scaler, meta

model, scaler, meta = load_artifacts()
best_name   = meta["best_model_name"]
uses_scaler = meta["uses_scaler"]
results     = meta["results"]

st.markdown("""
<style>
.title-box{background:linear-gradient(135deg,#1a73e8,#0d47a1);padding:2rem;border-radius:16px;color:white;text-align:center;margin-bottom:1.5rem}
.title-box h1{margin:0;font-size:2rem}
.title-box p{margin:.3rem 0 0;opacity:.85}
.pred-card{border-radius:16px;padding:1.5rem;text-align:center;color:white;font-size:1.1rem;margin-top:1rem}
.pred-card .temp{font-size:3rem;font-weight:700}
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="title-box">
  <h1>🌡️ Delhi Temperature Predictor</h1>
  <p>Powered by <strong>{best_name}</strong> &nbsp;·&nbsp; R² = {results[best_name]['R2']}</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("📊 Model Comparison")
    df_res = pd.DataFrame(results).T.reset_index()
    df_res.columns = ["Model","RMSE","MAE","R²"]
    df_res = df_res.sort_values("R²", ascending=False).reset_index(drop=True)

    def hl(row):
        s = "background-color:#e8f5e9;font-weight:bold" if row["Model"]==best_name else ""
        return [s]*len(row)

    st.dataframe(df_res.style.apply(hl,axis=1), hide_index=True, use_container_width=True)
    st.caption(f"✅ **{best_name}** selected for deployment")
    st.divider()
    st.subheader("ℹ️ Feature Guide")
    st.markdown("- **Humidity** – Relative humidity (%)\n- **Wind Speed** – km/h\n- **Pressure** – hPa\n- **Month** – 1–12\n- **Day of Year** – 1–365")

tab1, tab2 = st.tabs(["🎛️ Single Prediction", "📋 Batch Prediction"])

with tab1:
    st.subheader("Enter Weather Conditions")
    col1, col2 = st.columns(2)
    with col1:
        humidity   = st.slider("💧 Humidity (%)", 0.0, 100.0, 70.0, 0.5)
        wind_speed = st.slider("💨 Wind Speed (km/h)", 0.0, 50.0, 8.0, 0.5)
    with col2:
        pressure = st.slider("🌬️ Pressure (hPa)", 990.0, 1040.0, 1015.0, 0.5)
        month    = st.selectbox("📅 Month", list(range(1,13)),
                    format_func=lambda m: ["","Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][m])

    doy = int(pd.Timestamp(2023, month, 15).day_of_year)
    st.caption(f"📆 Estimated Day of Year: **{doy}**")

    if st.button("🔍 Predict Temperature", use_container_width=True, type="primary"):
        X_in = np.array([[humidity, wind_speed, pressure, month, doy]])
        if uses_scaler:
            X_in = scaler.transform(X_in)
        pred = model.predict(X_in)[0]

        if pred < 15:   label,col = "Cold ❄️","#2196f3"
        elif pred < 25: label,col = "Pleasant 😊","#43a047"
        elif pred < 32: label,col = "Warm ☀️","#ff9800"
        else:           label,col = "Hot 🔥","#f44336"

        st.markdown(f"""
        <div class="pred-card" style="background:linear-gradient(135deg,{col}cc,{col})">
          <div>Predicted Mean Temperature</div>
          <div class="temp">{pred:.1f} °C</div>
          <div style="font-size:1.2rem;margin-top:4px">{label}</div>
        </div>""", unsafe_allow_html=True)

        c1,c2,c3 = st.columns(3)
        c1.metric("RMSE", f"{results[best_name]['RMSE']} °C")
        c2.metric("MAE",  f"{results[best_name]['MAE']} °C")
        c3.metric("R²",   results[best_name]['R2'])

with tab2:
    st.subheader("Upload CSV for Batch Predictions")
    st.caption("Columns required: `humidity`, `wind_speed`, `meanpressure`, `month`, `day_of_year`")

    sample = pd.DataFrame({"humidity":[70,45,85],"wind_speed":[8,12,3],"meanpressure":[1015,1010,1018],"month":[1,4,7],"day_of_year":[15,105,196]})
    with st.expander("📥 Download Sample CSV"):
        st.dataframe(sample, hide_index=True)
        st.download_button("Download sample.csv", sample.to_csv(index=False).encode(), "sample_input.csv","text/csv")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        try:
            bdf = pd.read_csv(uploaded)
            req = ["humidity","wind_speed","meanpressure","month","day_of_year"]
            miss = [c for c in req if c not in bdf.columns]
            if miss:
                st.error(f"Missing columns: {miss}")
            else:
                Xb = bdf[req].values
                if uses_scaler: Xb = scaler.transform(Xb)
                bdf["predicted_meantemp (°C)"] = np.round(model.predict(Xb), 2)
                st.success(f"✅ Predicted {len(bdf)} rows!")
                st.dataframe(bdf, hide_index=True, use_container_width=True)
                st.download_button("📥 Download Results", bdf.to_csv(index=False).encode(), "predictions.csv","text/csv")
        except Exception as e:
            st.error(f"Error: {e}")

st.divider()
st.caption("Delhi Daily Climate Dataset · 6 models evaluated: Linear, Ridge, Lasso, Random Forest, Gradient Boosting, SVR")
