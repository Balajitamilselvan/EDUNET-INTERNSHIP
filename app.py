import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load(r"C:\Users\tamil\flood_model.pkl")

# Streamlit App Title
st.title(" Flood Risk Prediction App")

st.write("""
Enter the following parameters to predict the flood risk probability:
""")

# User Inputs
latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=20.0, step=0.01)
longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=78.0, step=0.01)
rainfall = st.slider("Rainfall (mm)", 0, 500, 150)
temperature = st.slider("Temperature (°C)", -20, 50, 30)
humidity = st.slider("Humidity (%)", 0, 100, 70)
river_discharge = st.number_input("River Discharge (m³/s)", min_value=0, max_value=10000, value=1000)
water_level = st.number_input("Water Level (m)", min_value=0.0, max_value=20.0, value=5.0)
elevation = st.number_input("Elevation (m)", min_value=0, max_value=8000, value=200)
land_cover = st.selectbox("Land Cover (Encoded)", [0, 1, 2, 3])  # Example encoded values
soil_type = st.selectbox("Soil Type (Encoded)", [0, 1, 2, 3])
population_density = st.number_input("Population Density (people per km²)", min_value=0, max_value=10000, value=500)
infrastructure = st.selectbox("Infrastructure (0=Low, 1=High)", [0, 1])
historical_floods = st.selectbox("Historical Floods (0=No, 1=Yes)", [0, 1])

# Prediction Button
if st.button("Predict Flood Risk"):
    input_features = pd.DataFrame([[
        latitude, longitude, rainfall, temperature, humidity, river_discharge,
        water_level, elevation, land_cover, soil_type,
        population_density, infrastructure, historical_floods
    ]], columns=model.feature_names_in_)

    risk_prob = model.predict_proba(input_features)[0][1] * 100  # Probability of flood risk

    st.success(f" Predicted Flood Risk Probability: {risk_prob:.2f}%")
