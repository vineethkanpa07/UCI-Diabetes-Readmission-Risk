import io
import logging
from pathlib import Path
from typing import Optional, Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.staticfiles import StaticFiles

from data_pipeline import create_cleaning_report, process_data, read_encounters_csv, validate_dataframe
from src import (
    ENCOUNTER_COLUMNS,
    EncounterCache,
    EncounterDataResponse,
    EncounterProcessingReport,
    EncounterStorage,
    EncounterUploadInfo,
    HealthResponse,
    PatientFeatures,
    ProcessConfig,
    RiskPrediction,
    TrainingReport,
    setup_logging,
)
from src.labels import ID_COLUMNS, id_label, load_id_labels
from src.metrics import model_metrics, range_counts, threshold_counts
from src.middleware import log_requests
from src.models import (
    MIN_COHORT_SIZE,
    AgeGroup,
    CohortResponse,
    Gender,
    LookupResponse,
    MetricsResponse,
    PriorInpatient,
    RangeResponse,
    Readmitted,
    ThresholdResponse,
)
from src.risk_model import (
    FEATURES,
    MODEL_NAMES,
    TARGET,
    load_model,
    load_test_predictions,
    predict_risk,
    save_model,
    train_model,
)
from src.storage import normalize_columns

setup_logging(verbose=False)
logger = logging.getLogger(__name__)

app = FastAPI(title="Diabetes Readmission Data API", version="1.0.0")
app.middleware("http")(log_requests)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

storage = EncounterStorage()
cache = EncounterCache()

# Where /train saves the model. Tests point this at a temporary folder.
MODEL_PATH = Path("models/risk_model.joblib")

# Readable names for the id columns, e.g. admission_type_id 1 -> "Emergency".
# The file never changes, so it is read once when the app starts.
ID_LABELS = load_id_labels()


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Return the application status and version."""
    return HealthResponse(status="ok", version=app.version)


@app.post("/upload", response_model=EncounterUploadInfo)
async def upload_encounters(file: UploadFile = File(...)):
    """Read diabetic_data.csv and replace the stored encounters."""
    filename = file.filename or ""
    if Path(filename).suffix.lower() != ".csv":
        logger.warning(f"Rejected upload with unsupported file type: {filename!r}")
        raise HTTPException(status_code=400, detail="Only .csv files are accepted")

    contents = await file.read()
    try:
        df = read_encounters_csv(io.BytesIO(contents))
    except pd.errors.EmptyDataError:
        logger.warning(f"Upload {filename} is empty")
        raise HTTPException(status_code=400, detail="The uploaded CSV file is empty")
    except pd.errors.ParserError as e:
        logger.warning(f"Could not parse {filename}: {e}")
        raise HTTPException(status_code=400, detail="The file could not be parsed as CSV; check its formatting")
    except UnicodeDecodeError as e:
        logger.warning(f"Encoding error in {filename}: {e}")
        raise HTTPException(status_code=400, detail="The file's text encoding is unsupported; please save it as UTF-8")

    df.columns = normalize_columns(df.columns)
    if set(df.columns) != set(ENCOUNTER_COLUMNS) or len(df.columns) != len(ENCOUNTER_COLUMNS):
        missing = sorted(set(ENCOUNTER_COLUMNS) - set(df.columns))
        extra = sorted(set(df.columns) - set(ENCOUNTER_COLUMNS))
        logger.warning(f"Upload {filename} has invalid columns; missing {missing}, extra {extra}")
        raise HTTPException(
            status_code=400,
            detail=f"CSV must have the 50 diabetic_data.csv columns; missing {missing}, extra {extra}",
        )

    if df.empty:
        logger.warning(f"Upload {filename} has no data rows")
        raise HTTPException(status_code=400, detail="The uploaded CSV has no data rows")

    df = df[ENCOUNTER_COLUMNS]

    storage.save(df)
    cache.invalidate()
    logger.info(f"Stored {len(df)} encounters from {filename}")

    return EncounterUploadInfo(
        filename=filename,
        rows=len(df),
        columns=len(df.columns),
        column_names=list(df.columns),
    )


@app.get("/encounters", response_model=EncounterDataResponse)
def get_encounters(limit: int = Query(default=100, ge=1, le=1000)):
    """Return up to limit stored encounters and the total count."""
    cached = cache.get(limit)
    if cached is not None:
        logger.info(f"Cache hit for /encounters with limit={limit}")
        return cached

    response: dict[str, Any]
    total_rows = storage.count_encounters()
    if total_rows == 0:
        response = {"data": [], "total_rows": 0}
    else:
        data = storage.select_columns(storage.columns(), limit=limit)
        response = {"data": data, "total_rows": total_rows}

    cache.set(limit, response)
    logger.info(f"Returning {len(response['data'])} of {total_rows} encounters")
    return response


@app.get("/encounters/search", response_model=list[dict])
def search_encounters(
    columns: list[str] = Query(default=["encounter_id", "age", "readmitted"]),
    readmitted: Optional[str] = Query(default=None, examples=["<30"]),
    age: Optional[str] = Query(default=None, examples=["[70-80)"]),
    gender: Optional[str] = None,
    admission_type_id: Optional[int] = None,
    limit: int = Query(default=100, ge=1, le=1000),
):
    """Return selected fields from encounters matching every given filter."""
    filters = {
        "readmitted": readmitted,
        "age": age,
        "gender": gender,
        "admission_type_id": admission_type_id,
    }
    try:
        results = storage.query_encounters(columns, filters, limit)
    except ValueError as error:
        logger.warning(f"Invalid search request: {error}")
        raise HTTPException(status_code=400, detail=str(error))

    logger.info(f"Search with columns {columns} returned {len(results)} encounters")
    return results


@app.post("/encounters/process", response_model=EncounterProcessingReport)
def process_encounters(config: ProcessConfig = ProcessConfig()):
    """Validate and clean the stored encounters, then replace them with the result."""
    df = storage.get()
    if df.empty:
        logger.warning("No encounters stored to process")
        raise HTTPException(status_code=400, detail="No encounters to process; upload a CSV first")

    config_dict = config.model_dump()
    required_columns = config_dict["validation"]["required_columns"]
    numeric_columns = config_dict["validation"]["numeric_columns"]

    missing = [col for col in numeric_columns if col not in df.columns]
    if missing:
        logger.warning(f"Encounters are missing numeric columns: {missing}")
        raise HTTPException(status_code=400, detail=f"Numeric columns not found in encounters: {missing}")

    logger.info(f"Processing {len(df)} encounters")

    try:
        validated_df = validate_dataframe(df, required_columns, numeric_columns)

        rows_removed_by_validation = len(df) - len(validated_df)
        logger.info(f"Validation removed {rows_removed_by_validation} rows")
        validated_copy = validated_df.copy()

        processed_df = process_data(validated_df, config_dict)
        logger.info(f"Processing produced {len(processed_df)} rows")

        report = create_cleaning_report(validated_copy, processed_df)

    except ValueError as error:
        logger.warning(f"Validation or processing failed: {error}")
        raise HTTPException(status_code=400, detail=str(error))

    if processed_df.empty:
        logger.warning("Processing removed every row; keeping the stored encounters")
        raise HTTPException(status_code=400, detail="Processing removed every row; check the config")

    storage.save(processed_df)
    cache.invalidate()
    logger.info("Stored processed encounters")

    return {
        "validation_rows_removed": rows_removed_by_validation,
        "cleaning_report": report,
    }


# --- Rohan: patient lookup ---

def get_test_encounter_ids():
    """Return the set of encounter_ids /train held out for testing.

    Returns None if there is no trained model yet (or it was saved by an older
    version without the list), so callers can tell "no model" apart from
    "not in the test set".
    """
    try:
        saved = load_model(MODEL_PATH)
    except FileNotFoundError:
        return None
    ids = saved.get("test_encounter_ids")
    return None if ids is None else set(ids)


def require_encounters():
    """Raise a 400 error if nothing has been uploaded yet."""
    if storage.count_encounters() == 0:
        logger.warning("Lookup requested before any encounters were uploaded")
        raise HTTPException(status_code=400, detail="No encounters stored; call /upload first")


# This route has to come before /encounters/{encounter_id}. Otherwise FastAPI
# would try to read "lookup" as an encounter id.
@app.get("/encounters/lookup", response_model=LookupResponse)
def lookup_encounters(
    age: Optional[AgeGroup] = Query(default=None, examples=["[70-80)"]),
    gender: Optional[Gender] = None,
    admission_type_id: Optional[int] = Query(
        default=None, ge=1, le=8, description="1 Emergency, 2 Urgent, 3 Elective, ... (IDS_mapping.csv)"
    ),
    prior_inpatient: Optional[PriorInpatient] = Query(
        default=None, description="Hospital stays in the year before: 0, 1 or 2+"
    ),
    readmitted: Optional[Readmitted] = Query(default=None, description="The real outcome: NO, >30 or <30"),
    test_set_only: bool = Query(
        default=False, description="Only show patients the model was not trained on"
    ),
    limit: int = Query(default=10, ge=1, le=50),
):
    """Return a short list of patients matching the filters, to pick one from.

    Each row says whether the patient is in the model's test set (in_test_set),
    so their risk score is a fair test. in_test_set is null before /train.
    """
    require_encounters()

    test_ids = get_test_encounter_ids()
    if test_set_only and test_ids is None:
        logger.warning("Test-set lookup requested before a model was trained")
        raise HTTPException(status_code=400, detail="No trained model; call /train first")

    rows = storage.lookup_encounters(
        age=age,
        gender=gender,
        admission_type_id=admission_type_id,
        prior_inpatient=prior_inpatient,
        readmitted=readmitted,
    )
    for row in rows:
        row["in_test_set"] = None if test_ids is None else row["encounter_id"] in test_ids
    if test_set_only:
        rows = [row for row in rows if row["in_test_set"]]

    shown = rows[:limit]
    for row in shown:
        row["admission_type"] = id_label(ID_LABELS, "admission_type_id", row["admission_type_id"])

    logger.info(f"Lookup returned {len(shown)} of {len(rows)} matching encounters")
    return {"total_matches": len(rows), "data": shown}


@app.get("/encounters/{encounter_id}", response_model=dict)
def get_encounter(encounter_id: int):
    """Return one stored encounter, with readable names for its id columns.

    The ID must be a positive whole number; an ID that isn't stored returns 404.
    """
    if encounter_id <= 0:
        logger.warning(f"Rejected encounter id {encounter_id}")
        raise HTTPException(status_code=400, detail="encounter_id must be a positive integer")
    require_encounters()

    encounter = storage.get_encounter(encounter_id)
    if encounter is None:
        logger.warning(f"Encounter {encounter_id} not found")
        raise HTTPException(status_code=404, detail=f"Encounter {encounter_id} not found")

    encounter["labels"] = {
        column: id_label(ID_LABELS, column, encounter.get(column)) for column in ID_COLUMNS
    }
    test_ids = get_test_encounter_ids()
    encounter["in_test_set"] = None if test_ids is None else encounter_id in test_ids

    logger.info(f"Returned encounter {encounter_id}")
    return encounter


@app.get("/cohort", response_model=CohortResponse)
def get_cohort(
    age: Optional[AgeGroup] = Query(default=None, examples=["[70-80)"]),
    admission_type_id: Optional[int] = Query(
        default=None, ge=1, le=8, description="1 Emergency, 2 Urgent, 3 Elective, ... (IDS_mapping.csv)"
    ),
    prior_inpatient: Optional[PriorInpatient] = Query(
        default=None, description="Hospital stays in the year before: 0, 1 or 2+"
    ),
    gender: Optional[Gender] = None,
):
    """Compare the 30-day readmission rate of similar patients with the overall rate.

    Every filter is optional; leaving one out means "any". Results are cached
    until the data changes.
    """
    if TARGET not in storage.columns():
        logger.warning("Cohort requested before the data was uploaded and processed")
        raise HTTPException(
            status_code=400,
            detail="No processed encounters; call /upload and then /encounters/process first",
        )

    filters = {
        "age": age,
        "admission_type_id": admission_type_id,
        "prior_inpatient": prior_inpatient,
        "gender": gender,
    }
    cached = cache.get_cohort(filters)
    if cached is not None:
        logger.info(f"Cache hit for /cohort with {filters}")
        return {**cached, "cache_hit": True}

    stats = storage.cohort_stats(**filters)
    response = {
        "filters": {name: value for name, value in filters.items() if value is not None},
        **stats,
        "small_cohort": stats["cohort_size"] < MIN_COHORT_SIZE,
    }
    cache.set_cohort(filters, response)
    logger.info(f"Cohort {response['filters']}: {stats['cohort_size']} encounters")
    return {**response, "cache_hit": False}


@app.post("/train", response_model=TrainingReport)
def train():
    """Train the readmission model on the processed encounters and save it."""
    try:
        df = storage.get()
    except pd.errors.DatabaseError as error:
        # e.g. a data/diabetes.db made by an older version of the app
        logger.warning(f"Could not read the stored encounters: {error}")
        raise HTTPException(
            status_code=400,
            detail="The stored data is from an older version of the app; "
            "call /upload and then /encounters/process again",
        )

    if df.empty or TARGET not in df.columns:
        logger.warning("Training requested before the data was uploaded and processed")
        raise HTTPException(
            status_code=400,
            detail="No processed encounters; call /upload and then /encounters/process first",
        )

    result = train_model(df)
    save_model(result, MODEL_PATH)
    return result["report"]


@app.post("/predict", response_model=RiskPrediction)
def predict(patient: PatientFeatures):
    """Return one patient's readmission risk score and level (low/medium/high)."""
    try:
        saved = load_model(MODEL_PATH)
    except FileNotFoundError:
        logger.warning("Prediction requested before a model was trained")
        raise HTTPException(status_code=400, detail="No trained model; call /train first")

    # A model saved before the features changed can't read the new ones.
    if saved["features"] != FEATURES:
        logger.warning(f"Saved model uses old features {saved['features']}")
        raise HTTPException(
            status_code=400, detail="The saved model is out of date; call /train again"
        )

    prediction = predict_risk(saved, patient.model_dump())
    logger.info(f"Predicted {prediction}")
    return prediction


def get_test_table():
    """Load the test patients' scores saved by /train, or raise a 400 error."""
    try:
        return load_test_predictions(MODEL_PATH)
    except FileNotFoundError:
        logger.warning("Metrics requested before a model was trained")
        raise HTTPException(status_code=400, detail="No trained model; call /train first")
    except KeyError:
        logger.warning("Metrics requested with a model saved by an older version")
        raise HTTPException(status_code=400, detail="The saved model is out of date; call /train again")


@app.get("/metrics", response_model=MetricsResponse)
def get_metrics():
    """Return ROC AUC, PR AUC, curve points and calibration bins for both models.

    Uses only the held-out test patients, so the scores show how the models do
    on patients they have never seen.
    """
    table = get_test_table()
    return {
        "test_patients": len(table),
        "readmission_rate": round(float(table["actual"].mean()), 4),
        "models": model_metrics(table),
    }


@app.get("/metrics/threshold", response_model=ThresholdResponse)
def get_threshold(t: float = Query(default=0.5, ge=0, le=1)):
    """Return how many test patients each model flags, catches and misses at threshold t.

    A patient is flagged when their score is >= t. t must be between 0 and 1.
    """
    table = get_test_table()
    counts = {name: threshold_counts(table, name, t) for name in MODEL_NAMES}
    logger.info(f"Threshold {t}: {counts}")
    return {
        "threshold": t,
        "test_patients": len(table),
        "readmitted": int((table["actual"] == 1).sum()),
        "models": counts,
    }


@app.get("/metrics/range", response_model=RangeResponse)
def get_range(
    low: float = Query(default=0.4, ge=0, le=1),
    high: float = Query(default=0.6, ge=0, le=1),
):
    """Return how many test patients each model scores between low and high,
    and how many of them were really readmitted.

    A patient is in the range when low <= score < high (high = 1 includes 1).
    Both must be between 0 and 1, and low can't be bigger than high.
    """
    if low > high:
        logger.warning(f"Rejected range with low {low} > high {high}")
        raise HTTPException(status_code=400, detail="low must be less than or equal to high")

    table = get_test_table()
    counts = {name: range_counts(table, name, low, high) for name in MODEL_NAMES}
    logger.info(f"Range {low}-{high}: {counts}")
    return {
        "low": low,
        "high": high,
        "test_patients": len(table),
        "models": counts,
    }
