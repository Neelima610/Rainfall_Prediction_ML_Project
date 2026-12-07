from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Rainfall Prediction", page_icon="🌧️", layout="wide")
st.title("🌧️ Rainfall Prediction")
st.write("Enter weather observations to estimate whether it may rain tomorrow.")
st.caption("Educational demo using historical Australian weather data.")

MODEL_PATH = Path(__file__).resolve().parent / "models" / "rainfall_prediction_model.joblib"
if not MODEL_PATH.exists():
    st.error("Model not found. Run all cells in the notebook first to train and save it.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

pipeline = load_model()
st.subheader("Weather details")
with st.form("weather_form"):
    a, b, c = st.columns(3)
    directions = ["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW"]
    with a:
        location = st.selectbox("Location", ["Sydney","Melbourne","Brisbane","Perth","Adelaide","Hobart","Darwin","Canberra","AliceSprings","MountGambier","NorfolkIsland","Woomera"])
        min_temp = st.number_input("Minimum temperature (°C)", value=12.0)
        max_temp = st.number_input("Maximum temperature (°C)", value=23.0)
        rainfall = st.number_input("Rainfall today (mm)", min_value=0.0, value=0.0)
        rain_today = st.selectbox("Did it rain today?", ["No","Yes"])
        evaporation = st.number_input("Evaporation (mm)", min_value=0.0, value=4.0)
        sunshine = st.number_input("Sunshine (hours)", min_value=0.0, max_value=24.0, value=7.0)
    with b:
        wind_gust_dir = st.selectbox("Wind gust direction", directions)
        wind_gust_speed = st.number_input("Wind gust speed (km/h)", min_value=0.0, value=35.0)
        wind_dir_9am = st.selectbox("Wind direction at 9am", directions)
        wind_dir_3pm = st.selectbox("Wind direction at 3pm", directions, index=4)
        wind_speed_9am = st.number_input("Wind speed at 9am (km/h)", min_value=0.0, value=13.0)
        wind_speed_3pm = st.number_input("Wind speed at 3pm (km/h)", min_value=0.0, value=17.0)
        temp_9am = st.number_input("Temperature at 9am (°C)", value=16.0)
        temp_3pm = st.number_input("Temperature at 3pm (°C)", value=22.0)
    with c:
        humidity_9am = st.slider("Humidity at 9am (%)", 0, 100, 70)
        humidity_3pm = st.slider("Humidity at 3pm (%)", 0, 100, 50)
        pressure_9am = st.number_input("Pressure at 9am (hPa)", value=1015.0)
        pressure_3pm = st.number_input("Pressure at 3pm (hPa)", value=1012.0)
        cloud_9am = st.slider("Cloud at 9am (oktas)", 0, 9, 4)
        cloud_3pm = st.slider("Cloud at 3pm (oktas)", 0, 9, 4)
    submitted = st.form_submit_button("Predict Rain Tomorrow", type="primary")

if submitted:
    row = pd.DataFrame([{
        "Location":location, "MinTemp":min_temp, "MaxTemp":max_temp,
        "Rainfall":rainfall, "Evaporation":evaporation, "Sunshine":sunshine,
        "WindGustDir":wind_gust_dir, "WindGustSpeed":wind_gust_speed,
        "WindDir9am":wind_dir_9am, "WindDir3pm":wind_dir_3pm,
        "WindSpeed9am":wind_speed_9am, "WindSpeed3pm":wind_speed_3pm,
        "Humidity9am":humidity_9am, "Humidity3pm":humidity_3pm,
        "Pressure9am":pressure_9am, "Pressure3pm":pressure_3pm,
        "Cloud9am":cloud_9am, "Cloud3pm":cloud_3pm,
        "Temp9am":temp_9am, "Temp3pm":temp_3pm, "RainToday":rain_today
    }])
    try:
        prediction = int(pipeline.predict(row)[0])
        probability = float(pipeline.predict_proba(row)[0, 1])
        st.divider()
        if prediction:
            st.warning("The model predicts: Rain tomorrow.")
        else:
            st.success("The model predicts: No rain tomorrow.")
        st.metric("Estimated probability of rain", f"{probability:.1%}")
        st.progress(min(max(probability, 0.0), 1.0))
        st.caption("This is a machine learning estimate, not an official weather forecast.")
    except Exception as error:
        st.error(f"Prediction could not be generated: {error}")
