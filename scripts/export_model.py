"""Save what's inside the trained model as files you can open.

models/risk_model.joblib is binary, so this writes:
  reports/model_coefficients.csv  every feature's weight, most important first
  reports/model_summary.json      intercept and how numeric columns were scaled

Runs automatically at the end of train_model.py, or on its own:
    python scripts/export_model.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_pipeline import load_id_mapping
from src.risk_model import CATEGORICAL_FEATURES, ID_COLUMNS, MODEL_PATH, NUMERIC_FEATURES

REPORT_DIR = Path("reports")


def describe(feature, mapping):
    """"discharge_disposition_id_23" -> its text from IDS_mapping.csv."""
    for col in ID_COLUMNS:
        if feature.startswith(col + "_"):
            return mapping.get(col, {}).get(feature[len(col) + 1:], "")
    return ""


def export(results=None):
    pipeline = joblib.load(MODEL_PATH)
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    mapping = load_id_mapping()

    names = [n.split("__", 1)[1] for n in preprocess.get_feature_names_out()]
    coefs = pd.DataFrame({"feature": names, "coefficient": model.coef_[0]})
    # odds_ratio > 1 raises the chance of readmission, < 1 lowers it
    # (for numbers it's per 1 standard deviation increase)
    coefs["odds_ratio"] = np.exp(coefs["coefficient"])
    coefs["description"] = [describe(n, mapping) for n in names]
    coefs = coefs.reindex(coefs["coefficient"].abs().sort_values(ascending=False).index)

    scaler = preprocess.named_transformers_["num"]
    summary = {
        **(results or {}),
        "model": "LogisticRegression(class_weight='balanced')",
        "intercept": round(float(model.intercept_[0]), 4),
        "numeric_scaling": {
            col: {"mean": round(float(m), 3), "std": round(float(s), 3)}
            for col, m, s in zip(NUMERIC_FEATURES, scaler.mean_, scaler.scale_)
        },
        "categorical_features": CATEGORICAL_FEATURES,
    }

    REPORT_DIR.mkdir(exist_ok=True)
    coefs.round(4).to_csv(REPORT_DIR / "model_coefficients.csv", index=False)
    (REPORT_DIR / "model_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote readable model files to {REPORT_DIR}/")


if __name__ == "__main__":
    export()
