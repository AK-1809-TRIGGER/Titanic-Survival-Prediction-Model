"""Exercise the real Streamlit script with its official AppTest harness."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class StreamlitTests(unittest.TestCase):
    def test_passenger_form(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py")).run()
        self.assertFalse(app.exception)
        app.radio[0].set_value("female")
        app.selectbox[0].set_value(1)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].label, "Estimated survival probability")
        self.assertTrue(app.metric[0].value.endswith("%"))


if __name__ == "__main__":
    unittest.main()
