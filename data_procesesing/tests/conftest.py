from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from src import EncounterCache, EncounterStorage

# 20 real rows from diabetic_data.csv, picked so every cleaning step has work:
# 2 expired/hospice discharges, one patient with 3 encounters, and a missing race.
SAMPLE_CSV = Path(__file__).resolve().parent.parent / "fixtures" / "sample_encounters.csv"


@pytest.fixture
def test_storage(tmp_path):
    return EncounterStorage(tmp_path / "test_encounters.db")


@pytest.fixture
def client(test_storage, monkeypatch):
    monkeypatch.setattr(main, "storage", test_storage)
    monkeypatch.setattr(main, "cache", EncounterCache())
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def sample_csv_path():
    return SAMPLE_CSV


@pytest.fixture
def sample_csv_bytes():
    return SAMPLE_CSV.read_bytes()


@pytest.fixture
def uploaded_encounters(client, sample_csv_bytes):
    response = client.post(
        "/upload",
        files={"file": ("sample_encounters.csv", sample_csv_bytes, "text/csv")},
    )
    assert response.status_code == 200
    return response.json()
