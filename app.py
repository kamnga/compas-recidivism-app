import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Recidivism Risk Prototype", layout="centered")

URL = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
FEATURES = ["age", "is_male", "priors_count", "juv_fel_count", "juv_misd_count",
            "juv_other_count", "felony", "jail_days"]


@st.cache_resource(show_spinner="Training the model...")
def train():
    raw = pd.read_csv(URL)
    df = raw[(raw["days_b_screening_arrest"].between(-30, 30)) &
             (raw["is_recid"] != -1) &
             (raw["c_charge_degree"] != "O") &
             (raw["score_text"] != "N/A")].copy()
    df["jail_days"] = (pd.to_datetime(df["c_jail_out"]) - pd.to_datetime(df["c_jail_in"])).dt.days.clip(lower=0)
    df["is_male"] = (df["sex"] == "Male").astype(int)
    df["felony"] = (df["c_charge_degree"] == "F").astype(int)
    df = df.dropna(subset=FEATURES + ["two_year_recid"])

    X = df[FEATURES].copy()
    X["jail_days"] = np.log1p(X["jail_days"])
    y = df["two_year_recid"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(max_iter=1000).fit(scaler.transform(X_train), y_train)
    return scaler, model


scaler, model = train()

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
