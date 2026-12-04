"""Readmission risk model: logistic regression baseline."""
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

MODEL_PATH = Path("models/risk_model.joblib")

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
ID_COLUMNS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]


def prepare(df):
    X = df[FEATURES].copy()
    X[ID_COLUMNS] = X[ID_COLUMNS].astype(str)  # ids are categories, not amounts
    return X


def train(df, model_path=MODEL_PATH):
    X_train, X_test, y_train, y_test = train_test_split(
        prepare(df), df[TARGET], test_size=0.2, random_state=42, stratify=df[TARGET]
    )
    pipeline = Pipeline([
        ("preprocess", ColumnTransformer([
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ])),
        # balanced because only ~9% of patients are readmitted within 30 days
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipeline.fit(X_train, y_train)
    auc = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])
    logger.info(f"Test ROC AUC: {auc:.3f}")

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    return {"test_roc_auc": round(auc, 4), "train_rows": len(X_train), "test_rows": len(X_test)}


class RiskModel:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = Path(model_path)
        self.pipeline = None

    def is_ready(self):
        if self.pipeline is None and self.model_path.exists():
            self.pipeline = joblib.load(self.model_path)
        return self.pipeline is not None

    def predict(self, patient):
        """Return the probability of readmission within 30 days for one patient dict."""
        return float(self.pipeline.predict_proba(prepare(pd.DataFrame([patient])))[0, 1])
