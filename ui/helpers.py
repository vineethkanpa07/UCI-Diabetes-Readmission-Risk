# helpers.py
# small helper functions for the app, kept out of app.py so they're easy to test
import pandas as pd

AGE_GROUPS = [
    "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
    "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)",
]

# admission_type_id -> name, from IDS_mapping.csv (same as static/cohort.js)
ADMISSION_TYPES = {
    1: "Emergency",
    2: "Urgent",
    3: "Elective",
    4: "Newborn",
    5: "Not Available",
    6: "NULL",
    7: "Trauma Center",
    8: "Not Mapped",
}

PRIOR_INPATIENT = {"0": "None", "1": "One", "2+": "Two or more"}

GENDERS = ["Female", "Male"]

# the readmitted column -> plain English
OUTCOMES = {
    "<30": "Readmitted within 30 days",
    ">30": "Readmitted after 30 days",
    "NO": "Not readmitted",
}

# The columns /predict needs (same as PatientFeatures in src/models.py).
FEATURES = [
    "age", "time_in_hospital", "num_lab_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient",
    "number_diagnoses", "discharge_disposition_id",
]

MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting",
}


def prior_inpatient_bucket(count):
    """Turn a number of past hospital stays into the /cohort bucket: "0", "1" or "2+"."""
    if count == 0:
        return "0"
    if count == 1:
        return "1"
    return "2+"


def patient_to_features(encounter):
    """Pick out the values /predict needs from a stored encounter."""
    features = {}
    for column in FEATURES:
        value = encounter[column]
        features[column] = value if column == "age" else int(value)
    return features


def patient_to_cohort_filters(encounter):
    """Pick the /cohort filters for a stored encounter (None means any)."""
    admission = encounter.get("admission_type_id")
    inpatient = encounter.get("number_inpatient")
    return {
        "age": encounter.get("age") if encounter.get("age") in AGE_GROUPS else None,
        "admission_type_id": admission if admission in ADMISSION_TYPES else None,
        "prior_inpatient": None if inpatient is None else prior_inpatient_bucket(inpatient),
        "gender": encounter.get("gender") if encounter.get("gender") in GENDERS else None,
    }


def would_be_flagged(score, threshold):
    """A patient is flagged if their score is at or above the threshold."""
    return score >= threshold


def curve_table(metrics, curve, x, y):
    """Turn one curve from /metrics into a table for st.line_chart, one line per model."""
    rows = []
    for name, model in metrics["models"].items():
        for point in model[curve]:
            rows.append({"model": MODEL_LABELS.get(name, name), x: point[x], y: point[y]})
    return pd.DataFrame(rows)
