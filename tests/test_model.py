import pytest

import main
from src.risk_model import age_to_number, load_model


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
    assert 0 <= report["roc_auc"] <= 1
    assert "number_inpatient" in report["features"]

    # the saved file holds the model and the ids of the held-out test patients
    saved = load_model(model_path)
    assert saved["report"] == report
    assert len(saved["test_encounter_ids"]) == 4
    stored_ids = {row["encounter_id"] for row in client.get("/encounters").json()["data"]}
    assert set(saved["test_encounter_ids"]) <= stored_ids


def test_load_model_without_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")
