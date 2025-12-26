import streamlit as st
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf

# -------------------------------
# Load Model & Scaler
# -------------------------------
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("BC_model.h5")
    with open("BC_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_artifacts()

# -------------------------------
# Expected Feature Names
# (MUST match training order)
# -------------------------------
FEATURE_NAMES = [
    "mean_radius", "mean_texture", "mean_perimeter", "mean_area",
    "mean_smoothness", "mean_compactness", "mean_concavity",
    "mean_concave_points", "mean_symmetry", "mean_fractal_dimension",
    "radius_error", "texture_error", "perimeter_error", "area_error",
    "smoothness_error", "compactness_error", "concavity_error",
    "concave_points_error", "symmetry_error", "fractal_dimension_error",
    "worst_radius", "worst_texture", "worst_perimeter", "worst_area",
    "worst_smoothness", "worst_compactness", "worst_concavity",
    "worst_concave_points", "worst_symmetry", "worst_fractal_dimension"
]

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🩺 Breast Cancer Prediction (ANN)")
st.write("Enter patient details to predict cancer type")

# -------------------------------
# Input Fields
# -------------------------------
input_data = []

for feature in FEATURE_NAMES:
    value = st.number_input(f"{feature}", min_value=0.0, format="%.4f")
    input_data.append(value)

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict"):
    # Convert to DataFrame
    input_df = pd.DataFrame([input_data], columns=FEATURE_NAMES)

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)
    probability = prediction[0][0]

    # Output
    if probability > 0.5:
        st.error(f"🔴 Malignant Cancer Detected (Probability: {probability:.2f})")
    else:
        st.success(f"🟢 Benign Tumor (Probability: {1 - probability:.2f})")
