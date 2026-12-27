"""Streamlit entry point: streamlit run streamlit_app.py."""

import streamlit as st

from predictor import get_pipeline, predict_passenger


st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")


@st.cache_resource
def load_model():
    return get_pipeline()


st.title("🚢 Titanic Survival Predictor")
st.caption("Educational model trained on a historical passenger dataset.")
with st.form("passenger"):
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox("Passenger class", [1, 2, 3])
        sex = st.radio("Recorded sex", ["male", "female"], horizontal=True)
    with right:
        age = st.slider("Age (years)", 0, 100, 28)
        fare = st.number_input("Ticket fare (£)", min_value=0.0, value=32.0, step=0.5)
    submitted = st.form_submit_button("Predict survival", type="primary")

if submitted:
    try:
        survived, probability = predict_passenger(pclass, sex, age, fare, model=load_model())
    except (OSError, ValueError):
        st.error("Unable to train or load the model. Check train.csv and the model setup.")
    else:
        if survived:
            st.success("Model prediction: survived")
        else:
            st.warning("Model prediction: did not survive")
        st.metric("Estimated survival probability", f"{probability:.1%}")
        st.progress(float(probability))
        st.caption("A statistical estimate, not a statement about any individual passenger.")

st.divider()
st.markdown(
    "**Model:** Logistic Regression · Passenger class, recorded sex, age and fare; "
    "two derived indicators for childhood and historical boarding priority."
)
st.caption("Historical associations in this dataset should not be generalized to present-day decisions.")
