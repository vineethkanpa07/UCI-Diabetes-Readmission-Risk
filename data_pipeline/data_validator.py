import logging

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "encounter_id", "patient_nbr", "race", "gender", "age",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient",
    "diag_1", "number_diagnoses", "A1Cresult", "insulin", "change",
    "diabetesMed", "readmitted",
]

READMITTED_VALUES = {"NO", ">30", "<30"}


def validate_dataframe(df):
    """Check the columns we rely on exist and the target has expected values."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        logger.error(f"Missing required columns: {missing}")
        raise ValueError(f"Missing required columns: {missing}")

    bad = set(df["readmitted"].dropna().unique()) - READMITTED_VALUES
    if bad:
        logger.error(f"Unexpected readmitted values: {bad}")
        raise ValueError(f"Unexpected readmitted values: {bad}")

    return df
