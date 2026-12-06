import pandas as pd
import pytest

import main

COHORT_ROWS = pd.DataFrame(
    {
        "age": ["[70-80)", "[70-80)", "[70-80)", "[70-80)",
                "[50-60)", "[50-60)", "[50-60)", "[50-60)"],
        "gender": ["Female", "Female", "Male", "Male", "Female", "Male", "Female", "Male"],
        "admission_type_id": [1, 1, 1, 3, 2, 3, 1, 2],
        "number_inpatient": [0, 2, 1, 0, 0, 3, 0, 1],
        "readmitted_30": [1, 1, 0, 0, 0, 0, 0, 0],
    }
)


@pytest.fixture
def cohort_storage(test_storage):
    test_storage.save(COHORT_ROWS)
    return test_storage


def upload_and_process(client, sample_csv_bytes):
    client.post("/upload", files={"file": ("sample.csv", sample_csv_bytes, "text/csv")})
    assert client.post("/encounters/process").status_code == 200


def test_cohort_stats_no_filters(cohort_storage):
    assert cohort_storage.cohort_stats() == {
        "cohort_size": 8,
        "cohort_readmission_rate": 0.25,
        "overall_readmission_rate": 0.25,
    }


@pytest.mark.parametrize(
    "filters, size, rate",
    [
        ({"age": "[70-80)"}, 4, 0.5),
        ({"gender": "Female"}, 4, 0.5),
        ({"admission_type_id": 1}, 4, 0.5),
        ({"prior_inpatient": "0"}, 4, 0.25),
        ({"prior_inpatient": "1"}, 2, 0.0),
        ({"prior_inpatient": "2+"}, 2, 0.5),
        ({"age": "[70-80)", "gender": "Female", "prior_inpatient": "2+"}, 1, 1.0),
    ],
)
def test_cohort_stats_filters(cohort_storage, filters, size, rate):
    stats = cohort_storage.cohort_stats(**filters)
    assert stats["cohort_size"] == size
    assert stats["cohort_readmission_rate"] == rate
    assert stats["overall_readmission_rate"] == 0.25


def test_empty_cohort_rate_is_none_not_zero(cohort_storage):
    stats = cohort_storage.cohort_stats(age="[90-100)")
    assert stats["cohort_size"] == 0
    assert stats["cohort_readmission_rate"] is None


def test_cohort_needs_processed_data(client, sample_csv_bytes):
    assert client.get("/cohort").status_code == 400
    client.post("/upload", files={"file": ("sample.csv", sample_csv_bytes, "text/csv")})
    assert client.get("/cohort").status_code == 400


def test_cohort_response(client, cohort_storage):
    response = client.get("/cohort", params={"age": "[70-80)", "gender": "Female"})
    assert response.status_code == 200
    assert response.json() == {
        "filters": {"age": "[70-80)", "gender": "Female"},
        "cohort_size": 2,
        "cohort_readmission_rate": 1.0,
        "overall_readmission_rate": 0.25,
        "small_cohort": True,
        "cache_hit": False,
    }


def test_cohort_cache_hit_in_any_param_order(client, cohort_storage):
    first = client.get("/cohort?gender=Female&prior_inpatient=0").json()
    second = client.get("/cohort?prior_inpatient=0&gender=Female").json()
    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert {**first, "cache_hit": True} == second


def test_cohort_different_filters_are_cached_separately(client, cohort_storage):
    client.get("/cohort", params={"gender": "Female"})
    response = client.get("/cohort", params={"gender": "Male"}).json()
    assert response["cache_hit"] is False


def test_cohort_cache_cleared_when_data_changes(client, cohort_storage, sample_csv_bytes):
    client.get("/cohort")
    assert client.get("/cohort").json()["cache_hit"] is True

    upload_and_process(client, sample_csv_bytes)
    response = client.get("/cohort").json()
    assert response["cache_hit"] is False
    assert response["cohort_size"] != 8


def test_small_cohort_flag(client, cohort_storage, monkeypatch):
    monkeypatch.setattr(main, "MIN_COHORT_SIZE", 5)
    assert client.get("/cohort").json()["small_cohort"] is False
    assert client.get("/cohort?prior_inpatient=1").json()["small_cohort"] is True


@pytest.mark.parametrize(
    "query",
    [
        "gender=female",
        "age=70-80",
        "prior_inpatient=3",
        "admission_type_id=0",
        "admission_type_id=9",
        "admission_type_id=abc",
    ],
)
def test_cohort_rejects_invalid_filters(client, cohort_storage, query):
    assert client.get(f"/cohort?{query}").status_code == 422


def test_cohort_on_real_processed_data(client, sample_csv_bytes):
    upload_and_process(client, sample_csv_bytes)

    everyone = client.get("/cohort").json()
    assert everyone["cohort_size"] == 16
    assert everyone["cohort_readmission_rate"] == everyone["overall_readmission_rate"]

    sizes = [
        client.get("/cohort", params={"prior_inpatient": bucket}).json()["cohort_size"]
        for bucket in ["0", "1", "2+"]
    ]
    assert sum(sizes) == 16


@pytest.mark.parametrize("path", ["/static/cohort.html", "/static/cohort.js", "/static/cohort.css"])
def test_cohort_page_files_are_served(client, path):
    assert client.get(path).status_code == 200


def test_cohort_page_has_panel(client):
    page = client.get("/static/cohort.html").text
    assert 'id="cohort-panel"' in page
    assert "cohort.js" in page
