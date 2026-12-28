# Titanic survival prediction

**[Open live Streamlit demo](https://titanic-survival-prediction-model-2bjpwmpxsdntkeek9bjalj.streamlit.app/)** · Enter a hypothetical passenger and run the classifier.

A reproducible binary-classification portfolio project using the Titanic Kaggle
training dataset. It demonstrates data preprocessing, feature engineering,
evaluation against a baseline, and serving the same trained model through a
FastAPI API and an independent Streamlit interface.

## Problem and design

Given passenger class, recorded sex, age and ticket fare, estimate the
probability that a passenger survived. Age and fare may be missing:
the pipeline learns their medians using only training rows. It adds
`IsChild` (age < 16) and `Priority` (female or child), scales numeric features,
then fits Logistic Regression. Training and serving use the same pipeline, so
feature engineering cannot silently diverge between the API and UI.

## Evaluation

Measured from the checked-in Kaggle training data (`891` rows), using a
stratified 80:20 train/test split (`712` training, `179` test), random seed 42.
All preprocessing is fitted after the split. The majority-class baseline and
model use the same test rows.

| Model | Accuracy | Balanced accuracy | F1 (survived) | ROC AUC |
|:--|--:|--:|--:|--:|
| Majority-class baseline | 61.45% | 50.00% | 0.000 | 0.500 |
| Logistic Regression | 78.21% | 76.33% | 0.707 | 0.852 |

Model confusion matrix (actual rows, predicted columns in order 0, 1):

| | Predicted 0 | Predicted 1 |
|:--|--:|--:|
| Actual 0 | 93 | 17 |
| Actual 1 | 22 | 47 |

These are one held-out split, not a leaderboard score, production business
impact, or evidence of generalization to new domains. Re-run training to
generate the complete report, including precision and recall. Verified with
Python 3.12, scikit-learn 1.8.0, pandas 2.2.3 and NumPy 2.3.5.

## Run locally

Python 3.12 recommended. No API keys, cloud account or paid service required.

```shell
git clone https://github.com/AK-1809-TRIGGER/Titanic-Survival-Prediction-Model.git
cd Titanic-Survival-Prediction-Model
python -m venv .venv
# Activate on Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python titanic.py
python -m unittest discover -s tests -v
```

The trainer writes `artifacts/pipeline.joblib` and `artifacts/metrics.json`.
These are generated locally and ignored by Git. If the bundle is absent,
the serving code trains the same pipeline in memory from the bundled data.
Do not deserialize Joblib artifacts from unknown or untrusted sources.

### Streamlit

```shell
streamlit run streamlit_app.py
```

Open the displayed local address (usually `http://localhost:8501`).
Choose an input and submit to get a predicted class and probability.
The UI does not need the API process. It trains the model once in memory from
`train.csv` and displays model evidence measured on the same held-out split,
without needing downloaded or serialized model artifacts.

#### Free Streamlit Community Cloud deployment

In your own Streamlit Community Cloud workspace, select **Create app** from a
GitHub repository. Use:

- Repository: `AK-1809-TRIGGER/Titanic-Survival-Prediction-Model`
- Branch: `main`
- Main file: `streamlit_app.py`
- Python: `3.12` (Advanced settings)
- Secrets: none required

The platform installs the checked-in `requirements.txt`, which includes the
ML dependencies and Streamlit. On first app execution, the model is trained
in memory from the bundled public competition data and reused for requests.
No personal data upload, external inference endpoint or AWS/GCP service is
required. Confirm that the app opens publicly, displays evaluation metrics
and successfully predicts a hypothetical passenger before sharing a live link.
A free Community Cloud app may sleep when idle; a visitor may need to wake it.

### FastAPI

```shell
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open interactive API docs at `http://localhost:8000/docs` or make a request:

```shell
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"pclass":3,"sex":"female","age":28,"fare":10.0}'
```

Response: `survived` (model-predicted class), `probability` (probability of
survival from 0 to 1), and `message`. Invalid inputs return HTTP 422. Use
`null` for unknown age or fare. GET `/health` verifies the model is available.

### Docker (API)

```shell
docker build -t titanic-predictor .
docker run --rm -p 127.0.0.1:8000:8000 titanic-predictor
```

The Dockerfile trains during build, runs as a non-root user, and starts
the API on port 8000 (or the platform's `PORT`). Its image health check
exercises `/health`. The image build is not verified here.

## Cloud deployment preparation

See the [AWS ECS Fargate / Google Cloud Run runbook](deploy/README.md) for
private registry and managed-container deployment recipes, a template for
an ECS task definition, test/cleanup steps, and cloud interview concepts.
No AWS/GCP service or cloud production deployment is claimed.

## Repository guide

| Path | Purpose |
|:--|:--|
| `train.csv` | Existing Kaggle training dataset |
| `titanic.ipynb` | Historical exploratory notebook; use the trainer for current evaluation |
| `features.py` | Train-fitted imputation and shared feature engineering |
| `titanic.py` | Reproducible split, pipeline training, evaluation, artifact generation |
| `predictor.py` | Shared inference |
| `app.py` | Validated HTTP API |
| `streamlit_app.py` | Interactive UI |
| `tests/` | Offline regression tests for model, API and UI |
| `.github/workflows/tests.yml` | Automated training and regression tests |

The historical `model.pkl` and `scaler.pkl` remain in the repository but
are not used by the current code. Regenerate the pipeline using the command
above rather than relying on older artifacts.

## Limitations and next steps

- One small historical dataset and a single held-out split; no external
  validation. Future work: grouped or repeated stratified cross-validation,
  calibration and comparison with a tree-based model.
- Recorded sex, class and the priority feature reflect historical
  circumstances and inequalities. This model is strictly an educational
  example and should not inform real-life safety or allocation decisions.
- The API and UI can run locally. A production cloud deployment and
  monitoring have not been established.

Dataset: [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data).
