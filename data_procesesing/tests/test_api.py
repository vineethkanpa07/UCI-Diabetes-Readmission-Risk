import pandas as pd

import main
from data_pipeline import process_data, read_encounters_csv
from src import ENCOUNTER_COLUMNS, EncounterStorage, ProcessConfig

# encounter_id of every fixture row, in file order
ORIGINAL_ENCOUNTER_IDS = [
    2278392, 149190, 64410, 500364, 16680, 35754, 55842, 63768, 12522, 15738,
    28236, 36900, 40926, 77076, 148530, 250872, 293118, 450210, 2309376, 11198010,
]

# after default processing: expired/hospice rows (293118, 450210) and the
# repeat visits of patient 41606064 (2309376, 11198010) are gone, sorted by encounter_id
PROCESSED_ENCOUNTER_IDS = [
    12522, 15738, 16680, 28236, 35754, 36900, 40926, 55842,
    63768, 64410, 77076, 148530, 149190, 250872, 500364, 2278392,
]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "version": main.app.version}


def test_upload_rejects_non_csv(client):
    response = client.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400


def test_upload_rejects_wrong_columns(client):
    csv = b"title,release_year,rating,genre\nMovie A,2020,8.0,Drama\n"
    response = client.post("/upload", files={"file": ("movies.csv", csv, "text/csv")})
    assert response.status_code == 400
    assert "missing" in response.json()["detail"]


def test_upload_normalizes_hyphenated_columns(uploaded_encounters):
    assert uploaded_encounters["rows"] == 20
    assert uploaded_encounters["columns"] == 50
    assert "glyburide_metformin" in uploaded_encounters["column_names"]
    assert "glyburide-metformin" not in uploaded_encounters["column_names"]


def test_encounters_persist(client, test_storage, uploaded_encounters):
    second_storage = EncounterStorage(test_storage.db_path)

    df = second_storage.get()
    assert second_storage.count_encounters() == 20
    assert list(df.columns) == ENCOUNTER_COLUMNS
    assert list(df["encounter_id"]) == ORIGINAL_ENCOUNTER_IDS
    # "?" is stored as missing, but "None" (test not done) is kept as text
    assert df["weight"].isna().all()
    assert (df["A1Cresult"] == "None").any()

    response = client.get("/encounters", params={"limit": 100})
    assert response.status_code == 200
    assert [row["id"] for row in response.json()["data"]] == list(range(1, 21))


def test_search_filters(client, uploaded_encounters):
    response = client.get(
        "/encounters/search",
        params={"columns": ["encounter_id", "readmitted"], "readmitted": "<30"},
    )
    assert response.status_code == 200
    rows = response.json()
    assert [row["encounter_id"] for row in rows] == [36900, 40926, 77076]
    assert set(rows[0]) == {"id", "encounter_id", "readmitted"}


def test_search_rejects_unknown_column(client, uploaded_encounters):
    response = client.get("/encounters/search", params={"columns": ["title"]})
    assert response.status_code == 400
    assert response.json()["detail"] == "Unsupported column: title"


def test_cache_and_processing(client, uploaded_encounters):
    response_100 = client.get("/encounters", params={"limit": 100})
    assert main.cache.get(100) == response_100.json()
    response_1 = client.get("/encounters", params={"limit": 1})
    assert main.cache.get(1) == response_1.json()

    # processing with the default config (no body) clears the cache
    process = client.post("/encounters/process")
    assert process.status_code == 200
    body = process.json()
    assert body["validation_rows_removed"] == 0
    report = body["cleaning_report"]
    assert report["rows_before"] == 20
    assert report["rows_after"] == 16
    assert report["columns_removed"] == 3  # weight, payer_code, medical_specialty
    assert report["columns_added"] == 1  # readmitted_30
    assert report["readmission_rate_30"] == 0.1875  # 3 of 16
    assert main.cache.get(100) is None
    assert main.cache.get(1) is None

    after = client.get("/encounters", params={"limit": 100}).json()
    assert after["total_rows"] == 16
    assert [row["encounter_id"] for row in after["data"]] == PROCESSED_ENCOUNTER_IDS
    assert [row["id"] for row in after["data"]] == list(range(1, 17))
    first = after["data"][0]
    assert "weight" not in first
    assert first["readmitted_30"] in (0, 1)
    # the missing race was filled instead of dropping the row
    races = {row["encounter_id"]: row["race"] for row in after["data"]}
    assert races[148530] == "Unknown"


def test_process_without_data(client):
    response = client.post("/encounters/process")
    assert response.status_code == 400


def test_process_removes_invalid_rows(client, uploaded_encounters, test_storage):
    df = test_storage.get().astype({"time_in_hospital": object})
    df.loc[0, "time_in_hospital"] = "lots"
    df.loc[1, "readmitted"] = "maybe"
    test_storage.save(df)

    body = client.post("/encounters/process").json()
    assert body["validation_rows_removed"] == 2
    assert body["cleaning_report"]["rows_before"] == 18


def test_process_config_can_turn_steps_off(sample_csv_path):
    df = read_encounters_csv(sample_csv_path)
    config = ProcessConfig(
        processing={
            "drop_columns": [],
            "exclude_discharge_ids": [],
            "first_encounter_only": False,
            "missing": {"enabled": False},
            "add_target": False,
        }
    ).model_dump()
    processed = process_data(df, config)
    assert len(processed) == 20
    assert list(processed.columns) == list(df.columns)
    assert pd.isna(processed["weight"]).all()
