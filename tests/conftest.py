from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from src import CohortCache, PatientStorage

# fixtures/sample_encounters.csv is FAKE data with the same columns as the
# real dataset, so the tests run without downloading anything
SAMPLE = Path(__file__).resolve().parent.parent / "fixtures" / "sample_encounters.csv"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "storage", PatientStorage(tmp_path / "test.db"))
    monkeypatch.setattr(main, "cache", CohortCache())
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def uploaded(client):
    response = client.post(
        "/upload", files={"file": ("sample.csv", SAMPLE.read_bytes(), "text/csv")}
    )
    assert response.status_code == 200
    return response.json()
