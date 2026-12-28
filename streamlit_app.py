"""Streamlit entry point: streamlit run streamlit_app.py."""

import streamlit as st

from predictor import predict_passenger
from titanic import train_and_evaluate


st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")


@st.cache_resource(show_spinner="Preparing the reproducible model...")
def load_demo_model():
    # Community Cloud starts with only the repository files. Train once in
    # memory from the bundled public dataset; never depend on remote artifacts.
    return train_and_evaluate()


st.title("🚢 Titanic Survival Predictor")
st.caption("Educational machine learning demo · Binary classification with Logistic Regression")
st.markdown(
    "Explore how a model trained on historical Titanic passenger records estimates "
    "survival. Change the four inputs below to compare hypothetical passengers."
)
try:
    model, report = load_demo_model()
except (OSError, ValueError):
    st.error("Unable to train the model from the bundled dataset. Please see the repository setup.")
    st.stop()

with st.form("passenger"):
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox("Passenger class", [1, 2, 3])
        sex = st.radio("Recorded sex", ["male", "female"], horizontal=True)
    with right:
        age = st.slider("Age (years)", 0, 100, 28)
        fare = st.number_input("Ticket fare (£)", min_value=0.0, max_value=600.0, value=32.0, step=0.5)
    submitted = st.form_submit_button("Predict survival", type="primary")

if submitted:
    try:
        survived, probability = predict_passenger(pclass, sex, age, fare, model=model)
    except (OSError, ValueError):
        st.error("Unable to evaluate these passenger inputs.")
    else:
        if survived:
            st.success("Model prediction: survived")
        else:
            st.warning("Model prediction: did not survive")
        st.metric("Estimated survival probability", f"{probability:.1%}")
        st.progress(float(probability))
        st.caption("This is a statistical estimate, not a statement about any individual passenger.")

st.divider()
st.subheader("Model evidence")
lr = report["logistic_regression"]
baseline = report["majority_baseline"]
a, b, c = st.columns(3)
a.metric("Test accuracy", f"{lr['accuracy']:.1%}")
b.metric("Majority baseline", f"{baseline['accuracy']:.1%}")
c.metric("ROC AUC", f"{lr['roc_auc']:.3f}")
st.caption(
    f"{report['records']:,} public dataset rows • {report['train_records']} training rows • "
    f"{report['test_records']} held-out rows • stratified split, random seed {report['seed']}."
)
with st.expander("How the model works"):
    st.markdown(
        "**Preprocessing:** train-fitted imputation, encoded recorded sex, "
        "derived childhood and historical boarding priority indicators, "
        "standardized features. **Classifier:** Logistic Regression."
    )
    st.markdown(
        f"F1 (survived): **{lr['f1']:.3f}** · Balanced accuracy: **{lr['balanced_accuracy']:.1%}**. "
        "These are measured on one held-out split, not a leaderboard result."
    )
    st.markdown(
        "The public demo runs inference locally inside Streamlit using the checked-in "
        "dataset, without an external inference API or paid API keys."
    )
st.caption(
    "Historical associations in this dataset should not inform present-day safety or allocation decisions."
)
st.caption("Source: [GitHub project](https://github.com/AK-1809-TRIGGER/Titanic-Survival-Prediction-Model) · [Kaggle Titanic data](https://www.kaggle.com/competitions/titanic/data)")
