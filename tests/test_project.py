"""Offline training, inference and API regression tests."""

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
from pathlib import Path

import pandas as pd
import joblib
from fastapi.testclient import TestClient

from app import app
from features import PassengerFeatures
from predictor import get_pipeline, predict_passenger
from titanic import train_and_evaluate, train_and_save


class TrainingTests(unittest.TestCase):
    def test_imputation_is_train_fitted(self):
        training = pd.DataFrame({"Pclass": [1, 2], "Sex": ["male", "female"],
                                 "Age": [10, 30], "Fare": [10, 30]})
        heldout = pd.DataFrame({"Pclass": [3, 3], "Sex": ["male", "male"],
                                "Age": [None, 100], "Fare": [None, 100]})
        prep = PassengerFeatures().fit(training)
        output = prep.transform(heldout)
        self.assertEqual(prep.age_median_, 20)
        self.assertEqual(output.iloc[0]["Age"], 20)
        self.assertEqual(output.iloc[0]["Fare"], 20)
        self.assertEqual(output.iloc[0]["IsChild"], 0)

    def test_reproducible_same_split_report(self):
        model, metrics = train_and_evaluate()
        _, repeat_metrics = train_and_evaluate()
        self.assertEqual(metrics, repeat_metrics)
        self.assertEqual(metrics["train_records"] + metrics["test_records"], metrics["records"])
        self.assertEqual(sum(map(sum, metrics["logistic_regression"]["confusion_matrix"])),
                         metrics["test_records"])
        self.assertGreater(metrics["logistic_regression"]["accuracy"],
                           metrics["majority_baseline"]["accuracy"])
        _, probability = predict_passenger(1, "female", None, None, model=model)
        self.assertTrue(0 <= probability <= 1)

    def test_trainer_writes_bundle(self):
        with tempfile.TemporaryDirectory() as path:
            with redirect_stdout(StringIO()):
                report = train_and_save(output_dir=path)
            self.assertTrue((Path(path) / "pipeline.joblib").is_file())
            self.assertTrue((Path(path) / "metrics.json").is_file())
            self.assertEqual(report["records"], 891)
            restored = joblib.load(Path(path) / "pipeline.joblib")
            expected, _ = train_and_evaluate()
            self.assertEqual(predict_passenger(1, "female", 28, 32, model=restored),
                             predict_passenger(1, "female", 28, 32, model=expected))

    def test_missing_artifact_trains_in_memory(self):
        with tempfile.TemporaryDirectory() as path:
            get_pipeline.cache_clear()
            try:
                with patch("predictor.DEFAULT_ARTIFACTS", Path(path)):
                    _, probability = predict_passenger(1, "female", 28, 32)
                    self.assertTrue(0 <= probability <= 1)
                    self.assertFalse((Path(path) / "pipeline.joblib").exists())
            finally:
                get_pipeline.cache_clear()


class APITests(unittest.TestCase):
    def test_health_prediction_and_shared_inference(self):
        sample = {"pclass": 3, "sex": "female", "age": 28, "fare": 10}
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").json(), {"status": "ok"})
            response = client.post("/predict", json=sample)
            self.assertEqual(response.status_code, 200)
            result = response.json()
            survived, probability = predict_passenger(**sample)
            self.assertEqual(result["survived"], survived)
            self.assertAlmostEqual(result["probability"], probability, places=4)
            missing = client.post("/predict", json={**sample, "age": None, "fare": None})
            self.assertEqual(missing.status_code, 200)

    def test_invalid_values_are_rejected(self):
        sample = {"pclass": 3, "sex": "male", "age": 28, "fare": 10}
        with TestClient(app) as client:
            for override in [{"sex": "unknown"}, {"age": -1}, {"pclass": 4}, {"fare": -2}]:
                with self.subTest(override=override):
                    self.assertEqual(client.post("/predict", json={**sample, **override}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
