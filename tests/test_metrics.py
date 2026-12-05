import pandas as pd
import pytest

import main
from src.metrics import threshold_counts
from src.risk_model import MODEL_NAMES

# A tiny made-up table so the counts are easy to check by hand:
# patients 1 and 2 were readmitted, 3 and 4 were not.
TABLE = pd.DataFrame({
    "encounter_id": [1, 2, 3, 4],
    "actual": [1, 1, 0, 0],
    "logistic_regression": [0.9, 0.3, 0.6, 0.1],
    "gradient_boosting": [0.8, 0.7, 0.2, 0.1],
})


@pytest.fixture
def model_path(tmp_path, monkeypatch):
    """Make /train save its model in a temporary folder, not in models/."""
    path = tmp_path / "models" / "risk_model.joblib"
    monkeypatch.setattr(main, "MODEL_PATH", path)
    return path


@pytest.fixture
def trained(client, uploaded_encounters, model_path):
    assert client.post("/encounters/process").status_code == 200
    assert client.post("/train").status_code == 200


def test_threshold_counts():
    # at 0.5 logistic regression flags patients 1 and 3
    assert threshold_counts(TABLE, "logistic_regression", 0.5) == {
        "flagged": 2, "caught": 1, "missed": 1, "false_alarms": 1,
    }
    # gradient boosting flags 1 and 2, so it catches both readmissions
    assert threshold_counts(TABLE, "gradient_boosting", 0.5) == {
        "flagged": 2, "caught": 2, "missed": 0, "false_alarms": 0,
    }


def test_threshold_extremes():
    # t = 0 flags everyone, t = 1 flags nobody here
    assert threshold_counts(TABLE, "logistic_regression", 0)["flagged"] == 4
    assert threshold_counts(TABLE, "logistic_regression", 1)["flagged"] == 0


def test_metrics_without_model(client, model_path):
    assert client.get("/metrics").status_code == 400
    assert client.get("/metrics/threshold?t=0.5").status_code == 400


def test_metrics(client, trained):
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()

    assert body["test_patients"] == 4
    assert set(body["models"]) == set(MODEL_NAMES)
    for name in MODEL_NAMES:
        result = body["models"][name]
        assert 0 <= result["roc_auc"] <= 1
        assert 0 <= result["pr_auc"] <= 1
        assert len(result["roc_curve"]) == 21  # thresholds 0.00 to 1.00
        assert result["calibration"]


def test_threshold_endpoint(client, trained):
    response = client.get("/metrics/threshold?t=0.3")
    assert response.status_code == 200
    body = response.json()

    assert body["threshold"] == 0.3
    for counts in body["models"].values():
        # every readmitted patient is either caught or missed
        assert counts["caught"] + counts["missed"] == body["readmitted"]
        assert counts["caught"] + counts["false_alarms"] == counts["flagged"]


@pytest.mark.parametrize("t", [-0.1, 1.5])
def test_threshold_out_of_range(client, trained, t):
    assert client.get(f"/metrics/threshold?t={t}").status_code == 422
