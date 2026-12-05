import sqlite3

import pytest

import main
from src.risk_model import (
    MODEL_NAMES,
    age_to_number,
    load_model,
    load_test_predictions,
    risk_level,
    save_model,
)

# One patient's values, as /predict expects them.
PATIENT = {
    "age": "[70-80)",
    "time_in_hospital": 5,
    "num_lab_procedures": 45,
    "num_medications": 15,
    "number_outpatient": 0,
    "number_emergency": 0,
    "number_inpatient": 2,
    "number_diagnoses": 8,
    "discharge_disposition_id": 1,
}


@pytest.fixture
def model_path(tmp_path, monkeypatch):
    """Make /train save its model in a temporary folder, not in models/."""
    path = tmp_path / "models" / "risk_model.joblib"
    monkeypatch.setattr(main, "MODEL_PATH", path)
    return path


def test_age_to_number():
    assert age_to_number("[0-10)") == 0
    assert age_to_number("[70-80)") == 70
    assert age_to_number("[90-100)") == 90


def test_train_without_data(client, model_path):
    response = client.post("/train")
    assert response.status_code == 400
    assert not model_path.exists()


def test_train_before_processing(client, uploaded_encounters, model_path):
    # uploaded but not processed, so there is no readmitted_30 column yet
    response = client.post("/train")
    assert response.status_code == 400
    assert "/encounters/process" in response.json()["detail"]
    assert not model_path.exists()


def test_train_after_processing(client, uploaded_encounters, model_path):
    assert client.post("/encounters/process").status_code == 200

    response = client.post("/train")
    assert response.status_code == 200
    report = response.json()

    # the 16 processed patients are split 80/20
    assert report["rows_trained"] + report["rows_tested"] == 16
    assert report["rows_tested"] == 4
    assert report["readmission_rate"] == 0.1875  # 3 of 16
    # one score per model
    assert set(report["roc_auc"]) == set(MODEL_NAMES)
    assert all(0 <= score <= 1 for score in report["roc_auc"].values())
    assert "number_inpatient" in report["features"]
    assert "discharge_disposition_id" in report["features"]

    # the saved file holds the model and the ids of the held-out test patients
    saved = load_model(model_path)
    assert saved["report"] == report
    assert len(saved["test_encounter_ids"]) == 4
    stored_ids = {row["encounter_id"] for row in client.get("/encounters").json()["data"]}
    assert set(saved["test_encounter_ids"]) <= stored_ids


def test_load_model_without_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")


def test_test_predictions_saved(client, uploaded_encounters, model_path):
    client.post("/encounters/process")
    client.post("/train")

    table = load_test_predictions(model_path)
    # one row per test patient: who, what really happened, and each model's score
    assert list(table.columns) == ["encounter_id", "actual"] + MODEL_NAMES
    assert len(table) == 4
    assert set(table["actual"]) <= {0, 1}
    for name in MODEL_NAMES:
        assert table[name].between(0, 1).all()
    assert table["encounter_id"].tolist() == load_model(model_path)["test_encounter_ids"]


def test_load_test_predictions_old_file(model_path):
    # a model file saved before test predictions were added
    save_model({"model": None, "features": ["age"]}, model_path)
    with pytest.raises(KeyError):
        load_test_predictions(model_path)
