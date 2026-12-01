import io
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from data_pipeline import create_cleaning_report, process_data, validate_dataframe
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

setup_logging(verbose=False)
logger = logging.getLogger(__name__)

app = FastAPI(title="Diabetes Readmission Risk API", version="0.1.0")
app.middleware("http")(log_requests)

storage = PatientStorage()
cache = CohortCache()
risk_model = RiskModel()


def risk_level(probability):
    # first-draft cutoffs, tune these once the model is evaluated
    if probability < 0.4:
        return "low"
    if probability < 0.6:
        return "medium"
    return "high"


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(status="ok", version=app.version)


@app.post("/upload", response_model=UploadInfo)
async def upload_data(file: UploadFile = File(...)):
    """Upload diabetic_data.csv, clean it, and replace the stored encounters."""
    filename = file.filename or ""
    if Path(filename).suffix.lower() != ".csv":
        raise HTTPException(status_code=400, detail="Only .csv files are accepted")

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents), na_values=["?", ""], keep_default_na=False, low_memory=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        logger.warning(f"Could not read {filename}: {error}")
        raise HTTPException(status_code=400, detail="The file could not be read as CSV")

    try:
        valid = validate_dataframe(df)
        cleaned = process_data(valid)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    storage.save(cleaned)
    cache.invalidate()
    return UploadInfo(filename=filename, cleaning_report=create_cleaning_report(df, cleaned))


@app.get("/patients")
def get_patients(limit: int = Query(default=20, ge=1, le=500)):
    if not storage.has_data():
        raise HTTPException(status_code=400, detail="No data loaded; upload the CSV first")
    return {"total_rows": storage.count(), "data": storage.get_patients(limit)}


@app.get("/patients/{encounter_id}")
def get_patient(encounter_id: int):
    if not storage.has_data():
        raise HTTPException(status_code=400, detail="No data loaded; upload the CSV first")
    patient = storage.get_patient(encounter_id)
    if patient is None:
        raise HTTPException(status_code=404, detail="Encounter not found")
    return patient


# --- Madhav: similar-patients comparison ---
@app.get("/cohort", response_model=CohortResponse)
def cohort(
    age_group: Optional[str] = Query(default=None, examples=["70-80"]),
    admission_type: Optional[int] = None,
    prior_inpatient: Optional[bool] = None,
    gender: Optional[str] = None,
    diag_group: Optional[str] = None,
):
    if not storage.has_data():
        raise HTTPException(status_code=400, detail="No data loaded; upload the CSV first")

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

    stats = storage.cohort_stats(filters)
    response = {"filters": {k: v for k, v in filters.items() if v is not None}, **stats}
    cache.set(filters, response)
    return {**response, "cache_hit": False}


# --- Tommy: risk prediction ---
@app.post("/predict", response_model=RiskResponse)
def predict(patient: PatientFeatures):
    if not risk_model.is_ready():
        raise HTTPException(status_code=503, detail="Model not trained; run scripts/train_model.py")
    probability = risk_model.predict(patient.model_dump())
    return RiskResponse(readmission_probability=round(probability, 4), risk_level=risk_level(probability))


@app.get("/patients/{encounter_id}/risk", response_model=RiskResponse)
def patient_risk(encounter_id: int):
    if not risk_model.is_ready():
        raise HTTPException(status_code=503, detail="Model not trained; run scripts/train_model.py")
    patient = storage.get_patient(encounter_id) if storage.has_data() else None
    if patient is None:
        raise HTTPException(status_code=404, detail="Encounter not found")
    probability = risk_model.predict({k: patient[k] for k in FEATURES})
    return RiskResponse(
        readmission_probability=round(probability, 4),
        risk_level=risk_level(probability),
        encounter_id=encounter_id,
    )
