"""
app.py - Streamlit frontend for the Titanic Survival API.
Run locally:  streamlit run app.py     (from inside the frontend/ folder)
"""
import os

import requests
import streamlit as st

# Your deployed Render URL goes here (or in Streamlit Secrets as API_URL).
DEFAULT_API_URL = "https://YOUR-APP-NAME.onrender.com"


def get_api_url() -> str:
    """Read API_URL from Streamlit secrets, then an environment variable, then the default."""
    try:
        if "API_URL" in st.secrets:
            return st.secrets["API_URL"].rstrip("/")
    except Exception:
        pass
    return os.getenv("API_URL", DEFAULT_API_URL).rstrip("/")


API_URL = get_api_url()

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")
st.title("🚢 Titanic Survival Predictor")
st.write("Enter a passenger's details and the model will estimate their chance of surviving.")

# ---- Input form: one widget per feature the model was trained on ----
col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
    sex = st.selectbox("Sex", ["male", "female"])
    age = st.number_input("Age", min_value=0.0, max_value=120.0, value=25.0, step=1.0)
    embarked = st.selectbox(
        "Port of embarkation", ["S", "C", "Q"],
        format_func=lambda x: {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}[x])
with col2:
    sibsp = st.number_input("Siblings / spouses aboard", min_value=0, max_value=10, value=0)
    parch = st.number_input("Parents / children aboard", min_value=0, max_value=10, value=0)
    fare = st.number_input("Fare (£)", min_value=0.0, max_value=600.0, value=15.0, step=1.0)

# ---- Send the details to the deployed API when the button is clicked ----
if st.button("Predict", type="primary"):
    payload = {"Pclass": pclass, "Sex": sex, "Age": age, "SibSp": int(sibsp),
               "Parch": int(parch), "Fare": fare, "Embarked": embarked}
    try:
        with st.spinner("Contacting the API (the free server may take ~1 minute to wake up)..."):
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=90)
        response.raise_for_status()
        data = response.json()
        prob = data["survival_probability"]
        if data["prediction"] == 1:
            st.success(f"✅ {data['result']}")
        else:
            st.error(f"❌ {data['result']}")
        st.metric("Survival probability", f"{prob * 100:.1f}%")
        st.progress(min(max(prob, 0.0), 1.0))
    except requests.exceptions.RequestException as err:
        st.warning(f"Could not reach the API at {API_URL}. Error: {err}")

st.caption(f"API: {API_URL}")
