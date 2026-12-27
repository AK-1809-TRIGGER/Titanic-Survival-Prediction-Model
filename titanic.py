"""Train, evaluate and serialize a reproducible, leakage-safe classifier."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLUMNS, PassengerFeatures


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "train.csv"
DEFAULT_ARTIFACTS = ROOT / "artifacts"
RANDOM_SEED = 42
TEST_SIZE = 0.2


def make_pipeline():
    return Pipeline([
        ("features", PassengerFeatures()),
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
    ])


def score_model(model, features, labels):
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def train_and_evaluate(csv_path=DEFAULT_DATA):
    df = pd.read_csv(csv_path)
    X, y = df[FEATURE_COLUMNS], df["Survived"]
    # Split the raw rows before fitting any preprocessing.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )
    pipeline = make_pipeline()
    pipeline.fit(X_train, y_train)
    baseline = DummyClassifier(strategy="most_frequent")
    # A dummy predictor needs only the number of observations, not passenger values.
    train_dummy = X_train[["Pclass"]]
    test_dummy = X_test[["Pclass"]]
    baseline.fit(train_dummy, y_train)
    report = {
        "dataset": Path(csv_path).name,
        "records": len(df),
        "train_records": len(X_train),
        "test_records": len(X_test),
        "seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
        "test_positive_fraction": float(y_test.mean()),
        "majority_baseline": score_model(baseline, test_dummy, y_test),
        "logistic_regression": score_model(pipeline, X_test, y_test),
    }
    return pipeline, report


def train_and_save(csv_path=DEFAULT_DATA, output_dir=DEFAULT_ARTIFACTS):
    pipeline, metrics = train_and_evaluate(csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_dir / "pipeline.joblib")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_ARTIFACTS)
    args = parser.parse_args()
    train_and_save(args.data, args.output)
