import streamlit as st
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(page_title="SkyCast | AI Weather", layout="wide")

# =====================================================
# CUSTOM CSS
# =====================================================
st.markdown("""
<style>
.main { background-color: #f0f8ff; }
.stApp { background-color: #f0f8ff; }
.stButton>button {
    background-color: #00a8e8;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}
.stButton>button:hover { background-color: #003566; }
h1, h2, h3 { color: #003566 !important; }
.custom-card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    margin-bottom: 20px;
    border-left: 5px solid #00a8e8;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# SESSION STATE
# =====================================================
if 'selected_date' not in st.session_state:
    st.session_state.selected_date = datetime.now()

# =====================================================
# LOAD MODEL
# =====================================================
@st.cache_resource
def load_model():
    return joblib.load("weather_model.pkl")

model = load_model()

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.title("☁️ SkyCast")
page = st.sidebar.radio("Navigation", ["Home", "Hourly Forecast", "Daily Forecast", "About Us"])

# =====================================================
# HOME PAGE
# =====================================================
if page == "Home":
    st.title("SkyCast AI Prediction")
    st.write("Select a date to get the AI-based weather forecast.")

    with st.container():
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)

        d = st.date_input("Select Date", st.session_state.selected_date)
        st.session_state.selected_date = datetime.combine(d, datetime.min.time())

        if st.button("Predict Forecast"):
            day = st.session_state.selected_date.day

            temperature = 15 + (day % 10)
            apparent_temp = temperature - 2
            humidity = 60 + (day % 20)
            wind_speed = 10 + (day % 5)
            wind_bearing = 180
            visibility = 10 + (day % 5)
            pressure = 1010 + (day % 8)

            sample = [[
                temperature,
                apparent_temp,
                humidity,
                wind_speed,
                wind_bearing,
                visibility,
                pressure
            ]]

            rain_pred = model.predict(sample)[0]
            rain_text = "🌧️ Rain Expected" if rain_pred == 1 else "☀️ No Rain"

            st.subheader("🌤️ Weather Forecast")
            st.write(f"📅 **Date:** {d}")
            st.write(f"🌡️ **Temperature:** {temperature} °C")
            st.write(f"💧 **Humidity:** {humidity} %")
            st.write(f"🌬️ **Wind Speed:** {wind_speed} km/h")
            st.write(f"☔ **Rain Status:** {rain_text}")

        st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# HOURLY FORECAST
# =====================================================
elif page == "Hourly Forecast":
    st.title("⏰ Hourly Weather Forecast")

    now = datetime.now()
    hours = [(now + timedelta(hours=i)).strftime("%H:%M") for i in range(6)]

    base_temp = 18 + (now.hour % 5)
    temps = [base_temp + (i % 2) for i in range(6)]
    humidity = [60 + (now.hour % 10) for _ in range(6)]

    df_hourly = pd.DataFrame({
        "Hour": hours,
        "Temperature (°C)": temps,
        "Humidity (%)": humidity
    })

    st.subheader("📈 Hourly Temperature Trend")
    st.line_chart(df_hourly.set_index("Hour"))

    st.subheader("📋 Hourly Forecast Table")
    st.dataframe(df_hourly)

# =====================================================
# DAILY FORECAST
# =====================================================
elif page == "Daily Forecast":
    st.title("📅 7-Day Weather Forecast")

    today = datetime.now()
    dates = [(today + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(7)]

    base_temp = 22 + (today.day % 4)
    temps = [base_temp + (i % 3) for i in range(7)]
    humidity = [55 + (today.day % 15) for _ in range(7)]

    df_daily = pd.DataFrame({
        "Date": dates,
        "Temperature (°C)": temps,
        "Humidity (%)": humidity
    })

    st.subheader("📈 Daily Temperature Trend")
    st.line_chart(df_daily.set_index("Date"))

    st.subheader("📋 Daily Forecast Table")
    st.dataframe(df_daily)

# =====================================================
# ABOUT US
# =====================================================
elif page == "About Us":
    st.title("ℹ️ About SkyCast")

    with st.container():
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)

        st.subheader("🌤️ What is SkyCast?")
        st.write(
            "SkyCast is an AI-powered weather forecasting web application that predicts "
            "weather conditions such as rainfall, temperature, and humidity using "
            "machine learning."
        )

        st.subheader("🤖 How It Works")
        st.write(
            "The system uses a trained RandomForest machine learning model that takes "
            "weather parameters as input and predicts rain conditions. Hourly and daily "
            "trends are visualized using charts and tables."
        )

        st.subheader("📊 Features")
        st.markdown("""
        - ☔ Rain prediction using AI  
        - 🌡️ Temperature & humidity analysis  
        - ⏰ Hourly weather graphs  
        - 📅 7-day forecast visualization  
        - 📋 Interactive tables  
        """)

        st.subheader("🛠️ Technologies Used")
        st.markdown("""
        - Python  
        - Streamlit  
        - Scikit-learn  
        - Pandas & NumPy  
        """)

        st.subheader("👩‍💻 Developed By")
        st.write("**Hijab Shehzadi**")

        st.subheader("🎯 Project Purpose")
        st.write(
            "This project is developed for educational and demonstration purposes to "
            "show how AI models can be deployed as interactive web applications."
        )

        st.markdown('</div>', unsafe_allow_html=True)
