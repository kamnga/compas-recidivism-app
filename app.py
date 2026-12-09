import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Recidivism Risk Prototype", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("recidivism_model.joblib")


saved = load_model()
scaler, model, FEATURES = saved["scaler"], saved["model"], saved["features"]

st.title("Two-Year Recidivism Risk Prototype")
st.caption("Logistic regression trained on the ProPublica COMPAS data (Broward County, FL, 2013–2014). Class prototype.")

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 18, 80, 30)
    sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
    charge = st.radio("Current charge", ["Felony", "Misdemeanor"], horizontal=True)
    jail_days = st.number_input("Days in jail for current charge", 0, 800, 1)
with col2:
    priors = st.number_input("Prior adult offenses", 0, 40, 1)
    juv_fel = st.number_input("Juvenile felonies", 0, 20, 0)
    juv_misd = st.number_input("Juvenile misdemeanors", 0, 20, 0)
    juv_other = st.number_input("Other juvenile offenses", 0, 20, 0)

row = pd.DataFrame([{
    "age": age, "is_male": int(sex == "Male"), "priors_count": priors,
    "juv_fel_count": juv_fel, "juv_misd_count": juv_misd, "juv_other_count": juv_other,
    "felony": int(charge == "Felony"), "jail_days": np.log1p(jail_days)}])
prob = model.predict_proba(scaler.transform(row[FEATURES]))[0, 1]

st.divider()
st.metric("Estimated chance of a new charge within two years", f"{prob:.0%}")
st.write("Prediction: **likely to reoffend**" if prob >= 0.5 else "Prediction: **not likely to reoffend**")
