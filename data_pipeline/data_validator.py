import logging

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "encounter_id", "patient_nbr", "race", "gender", "age",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient",
    "diag_1", "number_diagnoses", "A1Cresult", "insulin", "change",
    "diabetesMed", "readmitted",
]

NUMERIC_COLUMNS = [
    "encounter_id", "patient_nbr",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]

READMITTED_VALUES = {"NO", ">30", "<30"}


def drop_non_numeric_rows(df, numeric_columns=NUMERIC_COLUMNS):
    """Remove rows with non-numeric or negative values in numeric columns (from the MP1 validator)."""
    original_count = len(df)
    for col in numeric_columns:
        values = pd.to_numeric(df[col], errors="coerce")
        invalid = (values.isna() & df[col].notna()) | (values < 0)
        for i in df.index[invalid]:
            logger.warning(f"Invalid numeric value {df.at[i, col]!r} in column {col} at row {i}; removing row")
        df = df[~invalid].copy()
        df[col] = pd.to_numeric(df[col])

    removed = original_count - len(df)
    logger.debug(f"Valid rows: {len(df)}, removed rows: {removed}")
    return df


def validate_dataframe(df):
    """Check the columns we rely on exist, the target has expected values, and numbers are numbers.

    Returns the DataFrame with invalid numeric rows removed.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        logger.error(f"Missing required columns: {missing}")
        raise ValueError(f"Missing required columns: {missing}")

    bad = set(df["readmitted"].dropna().unique()) - READMITTED_VALUES
    if bad:
        logger.error(f"Unexpected readmitted values: {bad}")
        raise ValueError(f"Unexpected readmitted values: {bad}")

    return drop_non_numeric_rows(df)
