"""Exercise the real Streamlit script with its official AppTest harness."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from predictor import predict_passenger
from titanic import train_and_evaluate


class StreamlitTests(unittest.TestCase):
    def test_passenger_form_and_model_evidence(self):
        # The UI must be able to train in memory without a pre-built model.
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py")).run()
        self.assertFalse(app.exception)
        model, report = train_and_evaluate()
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Test accuracy"], f'{report["logistic_regression"]["accuracy"]:.1%}')
        self.assertEqual(metrics["Majority baseline"], f'{report["majority_baseline"]["accuracy"]:.1%}')
        self.assertEqual(metrics["ROC AUC"], f'{report["logistic_regression"]["roc_auc"]:.3f}')
        app.radio[0].set_value("female")
        app.selectbox[0].set_value(1)
        app.slider[0].set_value(28)
        app.number_input[0].set_value(32.0)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        survived, probability = predict_passenger(1, "female", 28, 32.0, model=model)
        self.assertEqual(app.metric[0].label, "Estimated survival probability")
        self.assertEqual(app.metric[0].value, f"{probability:.1%}")
        self.assertTrue(app.success if survived else app.warning)


if __name__ == "__main__":
    unittest.main()
