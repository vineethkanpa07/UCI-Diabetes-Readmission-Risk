import io
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from data_pipeline import clean_data, cleaning_report, read_csv, validate_dataframe
from src import (
    FEATURES,
    CohortCache,
    CohortResponse,
    HealthResponse,
    PatientFeatures,
    PatientStorage,
    RiskModel,
    RiskResponse,
    UploadInfo,
    setup_logging,
)
from src.middleware import log_requests
from src.models import AgeGroup, DiagGroup, Gender

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="Diabetes Readmission Risk API", version="0.1.0")
app.middleware("http")(log_requests)

storage = PatientStorage()
cache = CohortCache()
risk_model = RiskModel()


def require_data():
    if not storage.has_data():
        raise HTTPException(status_code=400, detail="No data loaded; run scripts/train_model.py or upload the CSV")


def require_model():
    if not risk_model.is_ready():
        raise HTTPException(status_code=503, detail="Model not trained; run scripts/train_model.py")


def risk_response(probability, encounter_id=None):
    # placeholder cutoffs, to be picked from the precision/recall results
    level = "low" if probability < 0.4 else "medium" if probability < 0.6 else "high"
    return RiskResponse(
        readmission_probability=round(probability, 4), risk_level=level, encounter_id=encounter_id
    )


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(status="ok", version=app.version)


@app.post("/upload", response_model=UploadInfo)
async def upload_data(file: UploadFile = File(...)):
    """Upload diabetic_data.csv, clean it and replace the stored encounters."""
    if Path(file.filename or "").suffix.lower() != ".csv":
        raise HTTPException(status_code=400, detail="Only .csv files are accepted")
    try:
        df = read_csv(io.BytesIO(await file.read()))
        validate_dataframe(df)
    except Exception as error:
        logger.warning(f"Bad upload {file.filename}: {error}")
        raise HTTPException(status_code=400, detail=f"Could not use this CSV: {error}")

    cleaned = clean_data(df)
    storage.save(cleaned)
    cache.invalidate()
    return UploadInfo(filename=file.filename, cleaning_report=cleaning_report(df, cleaned))


@app.get("/patients")
def get_patients(limit: int = Query(default=20, ge=1, le=500)):
    require_data()
    return {"total_rows": storage.count(), "data": storage.get_patients(limit)}


@app.get("/patients/{encounter_id}")
def get_patient(encounter_id: int):
    require_data()
    patient = storage.get_patient(encounter_id)
    if patient is None:
        raise HTTPException(status_code=404, detail="Encounter not found")
    return patient


# --- Madhav: similar-patients comparison ---
@app.get("/cohort", response_model=CohortResponse)
def cohort(
    age_group: Optional[AgeGroup] = None,
    admission_type: Optional[int] = None,
    prior_inpatient: Optional[bool] = None,
    gender: Optional[Gender] = None,
    diag_group: Optional[DiagGroup] = None,
):
    require_data()
    filters = {
        "age_group": age_group,
        "admission_type": admission_type,
        "prior_inpatient": prior_inpatient,
        "gender": gender,
        "diag_group": diag_group,
    }
    cached = cache.get(filters)
    if cached is not None:
        return {**cached, "cache_hit": True}

    response = {
        "filters": {k: v for k, v in filters.items() if v is not None},
        **storage.cohort_stats(**filters),
    }
    cache.set(filters, response)
    return {**response, "cache_hit": False}


# --- Tommy: risk prediction ---
@app.post("/predict", response_model=RiskResponse)
def predict(patient: PatientFeatures):
    require_model()
    return risk_response(risk_model.predict(patient.model_dump()))


@app.get("/patients/{encounter_id}/risk", response_model=RiskResponse)
def patient_risk(encounter_id: int):
    require_model()
    patient = get_patient(encounter_id)
    return risk_response(risk_model.predict({k: patient[k] for k in FEATURES}), encounter_id)
