import logging
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# The columns the model looks at. All are numbers, so the model can use them
# directly. "age" is stored as text like "[70-80)"; prepare_features turns it
# into a number.
FEATURES = [
    "age",
    "time_in_hospital",
    "num_lab_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

# The column the model learns to predict: 1 = readmitted within 30 days, 0 = not.
TARGET = "readmitted_30"


def age_to_number(age):
    """Turn an age range like "[70-80)" into its lower end, 70."""
    return int(age.split("-")[0].strip("["))


def prepare_features(df):
    """Return X (the feature columns) and y (the target) from cleaned encounters."""
    X = df[FEATURES].copy()
    X["age"] = X["age"].apply(age_to_number)
    y = df[TARGET]
    return X, y


def train_model(df):
    """Split the patients 80/20, train on the 80% and score on the 20%.

    Returns a dict with the trained model, the encounter_ids of the test
    patients (the model never saw them) and a report of the scores.
    """
    X, y = prepare_features(df)

    # Hold back 20% of patients to test on. stratify=y keeps the share of
    # readmitted patients (~9%) the same in both parts; random_state=42 gives
    # the same split every run.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # StandardScaler puts every column on the same scale (age ~0-90 and
    # visits ~0-20 would otherwise not be comparable). class_weight="balanced"
    # makes the rare readmitted patients count as much as the common ones.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    model.fit(X_train, y_train)

    # predict_proba gives [chance of 0, chance of 1] for each patient;
    # [:, 1] keeps the chance of being readmitted.
    test_chances = model.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, test_chances)

    report = {
        "rows_trained": len(X_train),
        "rows_tested": len(X_test),
        "readmission_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc), 4),
        "features": FEATURES,
    }
    logger.info(f"Trained on {len(X_train)} patients, test ROC AUC {report['roc_auc']}")

    return {
        "model": model,
        "features": FEATURES,
        "test_encounter_ids": df.loc[X_test.index, "encounter_id"].tolist(),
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
