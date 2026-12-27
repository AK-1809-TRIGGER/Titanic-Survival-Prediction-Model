"""One inference path for the API and Streamlit demo."""

from functools import lru_cache

import joblib
import pandas as pd

from titanic import DEFAULT_ARTIFACTS, DEFAULT_DATA, train_and_evaluate


@lru_cache(maxsize=1)
def get_pipeline():
    """Use a locally generated pipeline; otherwise train the bundled dataset.

    Joblib/pickle loading is only suitable for artifacts you created yourself.
    Legacy checked-in model.pkl/scaler.pkl are intentionally not loaded.
    """
    path = DEFAULT_ARTIFACTS / "pipeline.joblib"
    if path.is_file():
        return joblib.load(path)
    model, _ = train_and_evaluate(DEFAULT_DATA)
    return model


def predict_passenger(pclass, sex, age, fare, model=None):
    model = get_pipeline() if model is None else model
    frame = pd.DataFrame([{
        "Pclass": pclass, "Sex": sex, "Age": age, "Fare": fare,
    }])
    # Pandas can infer an object column for a single None; numeric NaN is desired.
    frame[["Age", "Fare"]] = frame[["Age", "Fare"]].apply(pd.to_numeric)
    survived = bool(model.predict(frame)[0])
    probability = float(model.predict_proba(frame)[0][1])
    return survived, probability
