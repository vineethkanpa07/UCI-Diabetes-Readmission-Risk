def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_upload_rejects_non_csv(client):
    response = client.post("/upload", files={"file": ("a.txt", b"hi", "text/plain")})
    assert response.status_code == 400


def test_upload_and_patients(client, uploaded):
    assert uploaded["cleaning_report"]["rows_after"] > 0
    body = client.get("/patients?limit=5").json()
    assert len(body["data"]) == 5


def test_cohort_cache(client, uploaded):
    first = client.get("/cohort?age_group=70-80&prior_inpatient=true").json()
    second = client.get("/cohort?prior_inpatient=true&age_group=70-80").json()
    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert first["cohort_size"] == second["cohort_size"]


def test_cohort_needs_data(client):
    assert client.get("/cohort").status_code == 400


def test_cohort_rejects_typo(client, uploaded):
    assert client.get("/cohort?gender=female").status_code == 422
