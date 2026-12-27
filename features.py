"""Shared, train-fitted passenger preprocessing for both serving interfaces."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


FEATURE_COLUMNS = ["Pclass", "Sex", "Age", "Fare"]
MODEL_COLUMNS = ["Pclass", "Sex", "Age", "Fare", "IsChild", "Priority"]


class PassengerFeatures(TransformerMixin, BaseEstimator):
    """Fit missing-value medians using training rows, then engineer features."""

    def fit(self, X, y=None):
        frame = X.loc[:, FEATURE_COLUMNS]
        self.age_median_ = float(frame["Age"].median())
        self.fare_median_ = float(frame["Fare"].median())
        if pd.isna(self.age_median_) or pd.isna(self.fare_median_):
            raise ValueError("Training data requires non-missing age and fare values.")
        return self

    def transform(self, X):
        check_is_fitted(self, ["age_median_", "fare_median_"])
        frame = X.loc[:, FEATURE_COLUMNS].copy()
        frame["Age"] = frame["Age"].fillna(self.age_median_)
        frame["Fare"] = frame["Fare"].fillna(self.fare_median_)
        frame["Sex"] = frame["Sex"].map({"male": 0, "female": 1})
        if frame[["Pclass", "Sex"]].isna().any().any():
            raise ValueError("Passenger class and sex must be valid categories.")
        frame["IsChild"] = frame["Age"] < 16
        frame["Priority"] = (frame["Sex"] == 1) | frame["IsChild"]
        return frame.loc[:, MODEL_COLUMNS].astype(float)

    def get_feature_names_out(self, input_features=None):
        return MODEL_COLUMNS
