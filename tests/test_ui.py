from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import main
from ui.api_client import ApiClient, ApiError
from ui.helpers import (
    curve_table,
    patient_to_cohort_filters,
    patient_to_features,
    prior_inpatient_bucket,
    would_be_flagged,
)

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")

ENCOUNTER = {
    "encounter_id": 149190, "age": "[10-20)", "gender": "Female",
    "admission_type_id": 1, "time_in_hospital": 3, "num_lab_procedures": 59,
    "num_medications": 18, "number_outpatient": 0, "number_emergency": 0,
    "number_inpatient": 0, "number_diagnoses": 9, "discharge_disposition_id": 1,
    "readmitted": ">30",
}


@pytest.fixture
def model_path(tmp_path, monkeypatch):
    path = tmp_path / "models" / "risk_model.joblib"
    monkeypatch.setattr(main, "MODEL_PATH", path)
    return path


@pytest.fixture
def api(client):
    """The Streamlit app's client, talking to the test API instead of a real server."""
    return ApiClient(client=client)


@pytest.fixture
def ready_api(api, sample_csv_bytes, model_path):
    """Data uploaded, processed and a model trained, all through the client."""
    api.upload("sample.csv", sample_csv_bytes)
    api.process()
    api.train()
    return api


# --- helpers ---

@pytest.mark.parametrize("count, bucket", [(0, "0"), (1, "1"), (2, "2+"), (7, "2+")])
def test_prior_inpatient_bucket(count, bucket):
    assert prior_inpatient_bucket(count) == bucket


def test_patient_to_features():
    assert patient_to_features(ENCOUNTER) == {
        "age": "[10-20)", "time_in_hospital": 3, "num_lab_procedures": 59,
        "num_medications": 18, "number_outpatient": 0, "number_emergency": 0,
        "number_inpatient": 0, "number_diagnoses": 9, "discharge_disposition_id": 1,
    }


def test_patient_to_cohort_filters():
    assert patient_to_cohort_filters(ENCOUNTER) == {
        "age": "[10-20)", "admission_type_id": 1, "prior_inpatient": "0", "gender": "Female",
    }


def test_patient_to_cohort_filters_skips_values_cohort_rejects():
    odd = {**ENCOUNTER, "gender": "Unknown/Invalid", "admission_type_id": 99}
    filters = patient_to_cohort_filters(odd)
    assert filters["gender"] is None
    assert filters["admission_type_id"] is None


def test_would_be_flagged():
    assert would_be_flagged(0.5, 0.5) is True  # at the threshold counts
    assert would_be_flagged(0.49, 0.5) is False


def test_curve_table():
    metrics = {"models": {"logistic_regression": {"roc_curve": [
        {"false_positive_rate": 0.0, "true_positive_rate": 0.0},
        {"false_positive_rate": 1.0, "true_positive_rate": 1.0},
    ]}}}
    table = curve_table(metrics, "roc_curve", "false_positive_rate", "true_positive_rate")
    assert list(table["model"]) == ["Logistic regression", "Logistic regression"]
    assert list(table["true_positive_rate"]) == [0.0, 1.0]


# --- API client ---

def test_client_health(api):
    assert api.health()["status"] == "ok"


def test_client_lookup_and_get_encounter(api, sample_csv_bytes):
    api.upload("sample.csv", sample_csv_bytes)
    api.process()
    results = api.lookup(gender="Female", age=None, limit=50)  # None filters aren't sent
    assert results["total_matches"] > 0
    first = results["data"][0]
    assert first["gender"] == "Female"
    assert api.get_encounter(first["encounter_id"])["encounter_id"] == first["encounter_id"]


def test_client_error_has_api_message(api, sample_csv_bytes):
    api.upload("sample.csv", sample_csv_bytes)
    with pytest.raises(ApiError, match="404: Encounter 1 not found"):
        api.get_encounter(1)


def test_client_validation_error_is_readable(api, sample_csv_bytes):
    api.upload("sample.csv", sample_csv_bytes)
    with pytest.raises(ApiError, match="422: gender"):
        api.lookup(gender="female")


def test_client_api_not_running():
    api = ApiClient(base_url="http://127.0.0.1:9")  # nothing listens on port 9
    with pytest.raises(ApiError, match="Can't reach the API"):
        api.health()


def test_client_predict_from_looked_up_patient(ready_api):
    encounter_id = ready_api.lookup(limit=1)["data"][0]["encounter_id"]
    patient = ready_api.get_encounter(encounter_id)
    prediction = ready_api.predict(patient_to_features(patient))
    assert 0 <= prediction["risk_score"] <= 1
    assert prediction["risk_level"] in ["low", "medium", "high"]


# --- the Streamlit page ---

def test_app_without_api_shows_error():
    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.session_state["client"] = ApiClient(base_url="http://127.0.0.1:9")
    app.run()
    assert not app.exception
    assert any("Can't reach the API" in error.value for error in app.error)


def test_app_before_setup_explains_what_to_do(api, model_path):
    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.session_state["client"] = api
    app.run()
    assert not app.exception
    errors = " ".join(error.value for error in app.error)
    assert "/train" in errors  # prediction and metrics say to train first


def test_app_find_and_load_patient(ready_api):
    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.session_state["client"] = ready_api
    app.run()
    assert not app.exception

    # search without the test-set-only box, so the tiny sample always has rows
    app.checkbox[0].uncheck()
    next(b for b in app.button if b.label == "Search").click()
    app.run()
    assert app.dataframe  # the results table

    picked = app.selectbox(key="pick_id").value
    next(b for b in app.button if b.label == "Load patient").click()
    app.run()
    assert not app.exception
    assert any(f"encounter {picked}" in header.value for header in app.subheader)

    # the prediction form was filled in from the patient
    patient = ready_api.get_encounter(picked)
    assert app.session_state["f_number_diagnoses"] == patient["number_diagnoses"]
    assert app.session_state["c_gender"] == patient["gender"]
    assert app.session_state["risk_score"] is not None
