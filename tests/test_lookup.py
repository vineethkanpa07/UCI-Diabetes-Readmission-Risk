import pandas as pd
import pytest

import main
from src.labels import id_label, load_id_labels
from src.risk_model import save_model

# 6 made-up encounters, so every lookup filter has something to keep and drop.
LOOKUP_ROWS = pd.DataFrame(
    {
        "encounter_id": [101, 102, 103, 104, 105, 106],
        "age": ["[70-80)", "[70-80)", "[70-80)", "[50-60)", "[50-60)", "[50-60)"],
        "gender": ["Female", "Male", "Female", "Male", "Female", "Male"],
        "admission_type_id": [1, 1, 3, 2, 1, 3],
        "number_inpatient": [0, 2, 1, 0, 3, 0],
        "readmitted": ["<30", "NO", ">30", "NO", "<30", "NO"],
    }
)


@pytest.fixture
def lookup_storage(test_storage):
    test_storage.save(LOOKUP_ROWS)
    return test_storage


# autouse: every test here gets its own empty model folder, so a model you
# trained locally (models/risk_model.joblib) can't change the results.
@pytest.fixture(autouse=True)
def model_path(tmp_path, monkeypatch):
    path = tmp_path / "models" / "risk_model.joblib"
    monkeypatch.setattr(main, "MODEL_PATH", path)
    return path


@pytest.fixture
def fake_model(model_path):
    """A saved "model" holding only the test set list: 102 and 105 were held out."""
    save_model({"test_encounter_ids": [102, 105]}, model_path)


def lookup_ids(client, **params):
    response = client.get("/encounters/lookup", params=params)
    assert response.status_code == 200
    return [row["encounter_id"] for row in response.json()["data"]]


# --- readable labels from IDS_mapping.csv ---

def test_load_id_labels():
    labels = load_id_labels()
    assert set(labels) == {"admission_type_id", "discharge_disposition_id", "admission_source_id"}
    assert labels["admission_type_id"]["1"] == "Emergency"
    assert labels["discharge_disposition_id"]["1"] == "Discharged to home"
    # leading space in the file is stripped
    assert labels["admission_source_id"]["7"] == "Emergency Room"
    # a description with commas inside quotes stays in one piece
    assert labels["discharge_disposition_id"]["19"] == "Expired at home. Medicaid only, hospice."


def test_id_label_unknown_and_missing():
    labels = load_id_labels()
    assert id_label(labels, "admission_type_id", 3) == "Elective"
    assert id_label(labels, "admission_type_id", 99) == "Unknown (99)"
    assert id_label(labels, "admission_type_id", None) is None


# --- GET /encounters/{encounter_id} ---

def test_get_encounter(client, uploaded_encounters):
    response = client.get("/encounters/149190")
    assert response.status_code == 200
    body = response.json()
    assert body["encounter_id"] == 149190
    assert body["age"] == "[10-20)"
    assert body["readmitted"] == ">30"
    assert body["labels"] == {
        "admission_type_id": "Emergency",
        "discharge_disposition_id": "Discharged to home",
        "admission_source_id": "Emergency Room",
    }
    assert body["in_test_set"] is None  # no model trained yet
    assert "id" not in body


def test_get_encounter_after_processing(client, uploaded_encounters):
    assert client.post("/encounters/process").status_code == 200
    body = client.get("/encounters/149190").json()
    assert body["readmitted_30"] == 0
    assert "weight" not in body  # processing drops it


def test_get_encounter_unknown_id(client, uploaded_encounters):
    response = client.get("/encounters/999999999")
    assert response.status_code == 404
    assert "999999999" in response.json()["detail"]


@pytest.mark.parametrize("encounter_id", [0, -5])
def test_get_encounter_rejects_non_positive_id(client, uploaded_encounters, encounter_id):
    assert client.get(f"/encounters/{encounter_id}").status_code == 400


def test_get_encounter_rejects_text_id(client, uploaded_encounters):
    assert client.get("/encounters/abc").status_code == 422


def test_get_encounter_needs_data(client):
    assert client.get("/encounters/149190").status_code == 400


def test_get_encounter_in_test_set(client, lookup_storage, fake_model):
    assert client.get("/encounters/102").json()["in_test_set"] is True
    assert client.get("/encounters/101").json()["in_test_set"] is False


# --- GET /encounters/lookup ---

def test_lookup_no_filters(client, lookup_storage):
    body = client.get("/encounters/lookup").json()
    assert body["total_matches"] == 6
    assert [row["encounter_id"] for row in body["data"]] == [101, 102, 103, 104, 105, 106]
    assert body["data"][0]["admission_type"] == "Emergency"
    assert body["data"][0]["in_test_set"] is None


@pytest.mark.parametrize(
    "params, expected",
    [
        ({"age": "[70-80)"}, [101, 102, 103]),
        ({"gender": "Female"}, [101, 103, 105]),
        ({"admission_type_id": 3}, [103, 106]),
        ({"prior_inpatient": "0"}, [101, 104, 106]),
        ({"prior_inpatient": "2+"}, [102, 105]),
        ({"readmitted": "<30"}, [101, 105]),
        ({"age": "[50-60)", "gender": "Male", "readmitted": "NO"}, [104, 106]),
        ({"age": "[90-100)"}, []),
    ],
)
def test_lookup_filters(client, lookup_storage, params, expected):
    assert lookup_ids(client, **params) == expected


def test_lookup_limit_keeps_total(client, lookup_storage):
    body = client.get("/encounters/lookup", params={"limit": 2}).json()
    assert body["total_matches"] == 6
    assert len(body["data"]) == 2


def test_lookup_test_set_only(client, lookup_storage, fake_model):
    assert lookup_ids(client, test_set_only=True) == [102, 105]
    assert lookup_ids(client, test_set_only=True, gender="Female") == [105]

    rows = client.get("/encounters/lookup").json()["data"]
    assert [row["in_test_set"] for row in rows] == [False, True, False, False, True, False]


def test_lookup_test_set_only_needs_model(client, lookup_storage, model_path):
    response = client.get("/encounters/lookup", params={"test_set_only": True})
    assert response.status_code == 400
    assert "/train" in response.json()["detail"]


def test_lookup_needs_data(client):
    assert client.get("/encounters/lookup").status_code == 400


@pytest.mark.parametrize(
    "query",
    [
        "gender=female",
        "age=70-80",
        "prior_inpatient=3",
        "admission_type_id=0",
        "admission_type_id=9",
        "readmitted=yes",
        "limit=0",
        "limit=51",
    ],
)
def test_lookup_rejects_invalid_filters(client, lookup_storage, query):
    assert client.get(f"/encounters/lookup?{query}").status_code == 422


def test_lookup_on_real_processed_data(client, uploaded_encounters):
    assert client.post("/encounters/process").status_code == 200
    body = client.get("/encounters/lookup", params={"limit": 50}).json()
    assert body["total_matches"] == 16
    ids = [row["encounter_id"] for row in body["data"]]
    assert ids == sorted(ids)
