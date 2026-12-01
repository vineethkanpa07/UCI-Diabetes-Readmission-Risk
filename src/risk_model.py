"""Readmission risk model (first draft: logistic regression baseline).

Train with:  python scripts/train_model.py
"""
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_pipeline.data_loaders import load_id_mapping

logger = logging.getLogger(__name__)

MODEL_PATH = Path("models/risk_model.joblib")
REPORT_DIR = Path("reports")

NUMERIC_FEATURES = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]
CATEGORICAL_FEATURES = [
    "age_group", "gender", "race", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "diag_1_group", "A1Cresult", "insulin", "change", "diabetesMed",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "readmitted_30"


def build_pipeline():
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    # class_weight="balanced" because only ~9% of patients are readmitted in 30 days
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    return Pipeline([("preprocess", preprocess), ("model", model)])


def prepare(df):
    X = df[FEATURES].copy()
    # ids are numbers in the csv but they are really categories
    for col in ID_COLUMNS:
        X[col] = X[col].astype(str)
    return X


def train(df, model_path=MODEL_PATH):
    X = prepare(df)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    auc = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])
    logger.info(f"Test ROC AUC: {auc:.3f}")

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    results = {"test_roc_auc": round(auc, 4), "train_rows": len(X_train), "test_rows": len(X_test)}
    export_readable(pipeline, results)
    return results


ID_COLUMNS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]


def describe_feature(feature, mapping):
    """Turn "discharge_disposition_id_23" into its text from IDS_mapping.csv."""
    for col in ID_COLUMNS:
        prefix = col + "_"
        if feature.startswith(prefix):
            return mapping.get(col, {}).get(feature[len(prefix):], "")
    return ""


def export_readable(pipeline, results, report_dir=REPORT_DIR):
    """Save what's inside the model as files you can open (the .joblib is binary).

    reports/model_coefficients.csv  one row per feature, sorted by importance
    reports/model_summary.json      scores, intercept and the scaling used
    """
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    coefs = pd.DataFrame({
        "feature": preprocess.get_feature_names_out(),
        "coefficient": model.coef_[0],
    })
    # odds_ratio > 1 means this raises the chance of readmission, < 1 lowers it.
    # for numeric features it's per 1 standard deviation increase
    coefs["odds_ratio"] = np.exp(coefs["coefficient"])
    coefs["feature"] = coefs["feature"].str.replace("num__", "").str.replace("cat__", "")
    try:
        mapping = load_id_mapping()
    except FileNotFoundError:
        mapping = {}
    coefs["description"] = coefs["feature"].apply(lambda f: describe_feature(f, mapping))
    coefs = coefs.reindex(coefs["coefficient"].abs().sort_values(ascending=False).index)
    coefs.round(4).to_csv(report_dir / "model_coefficients.csv", index=False)

    scaler = preprocess.named_transformers_["num"]
    summary = {
        **results,
        "model": "LogisticRegression(class_weight='balanced')",
        "intercept": round(float(model.intercept_[0]), 4),
        "numeric_scaling": {
            col: {"mean": round(float(m), 3), "std": round(float(sd), 3)}
            for col, m, sd in zip(NUMERIC_FEATURES, scaler.mean_, scaler.scale_)
        },
        "categorical_features": CATEGORICAL_FEATURES,
    }
    (report_dir / "model_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info(f"Wrote readable model files to {report_dir}/")


class RiskModel:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = Path(model_path)
        self.pipeline = None

    def is_ready(self):
        if self.pipeline is None and self.model_path.exists():
            self.pipeline = joblib.load(self.model_path)
        return self.pipeline is not None

    def predict(self, patient):
        """patient: dict with the FEATURES keys. Returns probability of <30 day readmission."""
        X = prepare(pd.DataFrame([patient]))
        return float(self.pipeline.predict_proba(X)[0, 1])
