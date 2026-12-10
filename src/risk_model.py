import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

# Columns whose values are amounts, so bigger means more (more visits, older).
# "age" is stored as text like "[70-80)"; feature_table turns it into a number.
NUMBER_FEATURES = [
    "age",
    "time_in_hospital",
    "num_lab_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

# Columns whose values are labels, not amounts. discharge_disposition_id says
# where the patient went after the hospital (1 = home, 3 = nursing facility, ...;
# see IDS_mapping.csv). 3 is not "three times" 1, so these get one-hot encoded.
CATEGORY_FEATURES = ["discharge_disposition_id"]

FEATURES = NUMBER_FEATURES + CATEGORY_FEATURES

# Plain-English names for /predict's explanation of what raised a patient's risk.
FEATURE_LABELS = {
    "age": "Age",
    "time_in_hospital": "Days in hospital",
    "num_lab_procedures": "Lab tests",
    "num_medications": "Medications",
    "number_outpatient": "Outpatient visits in the past year",
    "number_emergency": "Emergency visits in the past year",
    "number_inpatient": "Hospital stays in the past year",
    "number_diagnoses": "Number of diagnoses",
    "discharge_disposition_id": "Where the patient went after the hospital",
}

# The column the model learns to predict: 1 = readmitted within 30 days, 0 = not.
TARGET = "readmitted_30"

# The two models train_model builds; also the score column names in the
# test_predictions table.
MODEL_NAMES = ["logistic_regression", "gradient_boosting"]

# Cutoffs for the risk level, picked from the 13,998 test patients (logistic
# regression). The overall 30-day readmission rate is 9.0%.
#   low    score < 0.40           29% of patients, 5.2% readmitted (0.6x average)
#   medium 0.40 <= score < 0.60   58% of patients, 8.7% readmitted (1.0x average)
#   high   score >= 0.60          13% of patients, 18.7% readmitted (2.1x average)
# So "medium" means about average risk and "high" means about twice the average.
LOW_CUTOFF = 0.4
HIGH_CUTOFF = 0.6

# /predict only lists a factor if it moves the score by at least this much;
# smaller effects (like 45 lab tests vs. a typical 44) are just noise.
MIN_EFFECT = 0.01


def age_to_number(age):
    """Turn an age range like "[70-80)" into its lower end, 70."""
    return int(age.split("-")[0].strip("["))


def feature_table(df):
    """Return just the feature columns, with age turned into a number."""
    X = df[FEATURES].copy()
    X["age"] = X["age"].apply(age_to_number)
    return X


def prepare_features(df):
    """Return X (the feature columns) and y (the target) from cleaned encounters."""
    return feature_table(df), df[TARGET]


def typical_patient(df):
    """Return the most typical value of each feature in df.

    Number columns use the median (the middle value); age and the discharge
    destination use the most common value. /predict compares a patient with
    this to explain what raised their risk.
    """
    typical = {}
    for column in FEATURES:
        if column in NUMBER_FEATURES and column != "age":
            typical[column] = int(df[column].median())
        else:
            typical[column] = df[column].mode()[0]
    # turn numpy numbers into plain Python ones so they show up cleanly in JSON
    return {column: value.item() if hasattr(value, "item") else value for column, value in typical.items()}


def train_model(df):
    """Split the patients 80/20, train two models on the 80% and score them on the 20%.

    Returns a dict with:
      model: the logistic regression, which /predict uses
      test_encounter_ids: the patients held out for testing (never trained on)
      test_predictions: one row per test patient with the real outcome and
        both models' scores (what /metrics needs)
      typical_patient: the typical value of each feature among the training
        patients (used to explain predictions)
      report: the scores
    """
    X, y = prepare_features(df)

    # Hold back 20% of patients to test on. stratify=y keeps the share of
    # readmitted patients (~9%) the same in both parts; random_state=42 gives
    # the same split every run.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Number columns: StandardScaler puts them on the same scale (age ~0-90 and
    # visits ~0-20 would otherwise not be comparable).
    # Category columns: OneHotEncoder makes one yes/no column per value
    # ("went home?", "went to a nursing facility?", ...). handle_unknown="ignore"
    # means a value never seen in training just gets "no" everywhere, and
    # sparse_output=False gives a plain table, which gradient boosting needs.
    columns = make_column_transformer(
        (StandardScaler(), NUMBER_FEATURES),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORY_FEATURES),
    )

    # Two models on the same columns and the same split, so they compare fairly.
    # class_weight="balanced" makes the rare readmitted patients count as much
    # as the common ones. clone() gives the second model its own copy of the
    # column step, so the two don't share one.
    models = {
        "logistic_regression": make_pipeline(
            columns,
            LogisticRegression(class_weight="balanced", max_iter=1000),
        ),
        "gradient_boosting": make_pipeline(
            clone(columns),
            HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
        ),
    }

    # One row per test patient: who they are and what really happened...
    test_predictions = pd.DataFrame({
        "encounter_id": df.loc[X_test.index, "encounter_id"].to_numpy(),
        "actual": y_test.to_numpy(),
    })
    roc_auc = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        # ...plus each model's score. predict_proba gives [chance of 0, chance of 1]
        # for each patient; [:, 1] keeps the chance of being readmitted.
        test_predictions[name] = model.predict_proba(X_test)[:, 1]
        roc_auc[name] = round(float(roc_auc_score(y_test, test_predictions[name])), 4)

    report = {
        "rows_trained": len(X_train),
        "rows_tested": len(X_test),
        "readmission_rate": round(float(y.mean()), 4),
        "roc_auc": roc_auc,
        "features": FEATURES,
    }
    logger.info(f"Trained on {len(X_train)} patients, test ROC AUC {roc_auc}")

    return {
        "model": models["logistic_regression"],
        "features": FEATURES,
        "test_encounter_ids": test_predictions["encounter_id"].tolist(),
        "test_predictions": test_predictions,
        # from the training patients only, so the test patients stay unseen
        "typical_patient": typical_patient(df.loc[X_train.index]),
        "report": report,
    }


def save_model(result, path):
    """Save the dict from train_model to a file, creating its folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, path)
    logger.info(f"Saved model to {path}")


def load_model(path):
    """Load a dict saved by save_model. Raises FileNotFoundError if there is none."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}; call /train first")
    return joblib.load(path)


def load_test_predictions(path):
    """Return the test patients' table saved by /train.

    Columns: encounter_id, actual (1 = readmitted within 30 days, 0 = not) and
    one score column per model in MODEL_NAMES. Raises FileNotFoundError if
    there is no model, KeyError if it was saved before this table existed.
    """
    saved = load_model(path)
    if "test_predictions" not in saved:
        raise KeyError("The saved model has no test predictions; call /train again")
    return saved["test_predictions"]


def risk_level(score):
    """Turn a risk score into "low", "medium" or "high" using the cutoffs above."""
    if score < LOW_CUTOFF:
        return "low"
    if score < HIGH_CUTOFF:
        return "medium"
    return "high"


def score_patient(model, patient):
    """Return the model's risk score for one patient (a dict with one value per feature)."""
    # The model expects a table, so make a table with one row.
    X = feature_table(pd.DataFrame([patient]))
    return float(model.predict_proba(X)[0, 1])


def top_factors(saved, patient, score, how_many=3):
    """Return the columns that raised this patient's risk the most.

    "What if" test: for each column, swap in the typical patient's value and
    rescore. If the score drops, this patient's value for that column raised
    their risk, by the size of the drop.
    """
    typical = saved["typical_patient"]
    factors = []
    for column in FEATURES:
        if patient[column] == typical[column]:
            continue  # same as a typical patient, so it can't explain anything
        what_if = {**patient, column: typical[column]}
        effect = score - score_patient(saved["model"], what_if)
        if effect >= MIN_EFFECT:
            factors.append({
                "feature": column,
                "label": FEATURE_LABELS[column],
                "value": patient[column],
                "typical_value": typical[column],
                "effect": round(effect, 4),
            })
    # biggest effect first, then keep the top few
    factors.sort(key=lambda factor: factor["effect"], reverse=True)
    return factors[:how_many]


def predict_risk(saved, patient):
    """Return the risk score, level and top risk factors for one patient.

    saved: the dict from load_model. patient: a dict with one value per feature.
    """
    score = score_patient(saved["model"], patient)
    return {
        "risk_score": round(score, 4),
        "risk_level": risk_level(score),
        "top_factors": top_factors(saved, patient, score),
    }
