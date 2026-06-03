from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "gender_submission.csv"

EDA_REPORT_PATH = REPORTS_DIR / "eda_summary.md"
MODEL_SELECTION_PATH = REPORTS_DIR / "model_selection.csv"
MODEL_PATH = MODELS_DIR / "gradient_boosting_model.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
SUBMISSION_PATH = SUBMISSIONS_DIR / "submission.csv"

RANDOM_SEED = 42
