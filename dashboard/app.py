import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import predictor

st.set_page_config(page_title="Crop AI Dashboard", layout="wide")

st.title("🌾 Crop AI – Disease Detection & Recommendations")


# -----------------------------
# Disease Detection Section
# -----------------------------
st.header("🩺 Crop Disease Detection")
st.caption("Supports pepper, potato and tomato leaves.")

uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and st.button("Predict Disease"):
    try:
        with st.spinner("Predicting disease (the first run loads the model)..."):
            result = predictor.predict_disease(uploaded_file.getvalue())
    except ValueError as e:
        st.error(str(e))
    else:
        label, conf = result["disease_label"], result["confidence"]
        st.image(uploaded_file, caption="Uploaded leaf image", width=350)
        if conf < 0.60:
            st.warning(
                f"⚠️ Model is not confident.\n\nPredicted: **{label}**\n\nConfidence: **{conf:.2f}**"
            )
        else:
            st.success(f"Disease: {label}")
            st.write(f"Confidence: {conf:.2f}")


st.markdown("---")

# -----------------------------
# Crop Recommendation Section
# -----------------------------
st.header("🌱 Crop Recommendation")

with st.form("crop_form"):
    N = st.number_input("Nitrogen (N)", value=90.0, min_value=0.0)
    P = st.number_input("Phosphorus (P)", value=42.0, min_value=0.0)
    K = st.number_input("Potassium (K)", value=43.0, min_value=0.0)
    temperature = st.number_input("Temperature (°C)", value=22.0)
    humidity = st.number_input("Humidity (%)", value=80.0, min_value=0.0, max_value=100.0)
    ph = st.number_input("pH", value=6.5, min_value=0.0, max_value=14.0)
    rainfall = st.number_input("Rainfall (mm)", value=200.0, min_value=0.0)

    submit_crop = st.form_submit_button("Recommend Crop")

if submit_crop:
    crop = predictor.recommend_crop(N, P, K, temperature, humidity, ph, rainfall)
    st.success(f"Recommended Crop: {crop}")


st.markdown("---")

# -----------------------------
# Fertilizer Recommendation Section
# -----------------------------
st.header("💧 Fertilizer Recommendation")

with st.form("fert_form"):
    fert_temperature = st.number_input("Temperature (°C)", value=26.0)
    fert_humidity = st.number_input("Humidity (%)", value=52.0, min_value=0.0, max_value=100.0)
    moisture = st.number_input("Moisture", value=38.0, min_value=0.0)

    soil_type = st.selectbox("Soil Type", predictor.SOIL_TYPES)
    crop_type = st.selectbox("Crop Type", predictor.CROP_TYPES)

    nitrogen = st.number_input("Nitrogen", value=37.0, min_value=0.0)
    potassium = st.number_input("Potassium", value=0.0, min_value=0.0)
    phosphorous = st.number_input("Phosphorous", value=0.0, min_value=0.0)

    submit_fert = st.form_submit_button("Recommend Fertilizer")

if submit_fert:
    fertilizer = predictor.recommend_fertilizer(
        fert_temperature, fert_humidity, moisture, soil_type, crop_type,
        nitrogen, potassium, phosphorous,
    )
    st.success(f"Recommended Fertilizer: {fertilizer}")
