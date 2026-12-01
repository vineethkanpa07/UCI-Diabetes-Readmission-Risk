import logging

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

# columns that are mostly missing (weight ~97%, payer_code ~40%)
DROP_COLUMNS = ["weight", "payer_code"]

# discharge_disposition_id values for expired or hospice patients.
# they can't be readmitted, so they are removed (see IDS_mapping.csv)
EXPIRED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]

# admission_type_id -> readable name (from IDS_mapping.csv).
# 5 "Not Available", 6 "NULL" and 8 "Not Mapped" all mean we don't know.
ADMISSION_TYPES = {
    1: "Emergency",
    2: "Urgent",
    3: "Elective",
    4: "Newborn",
    5: "Unknown",
    6: "Unknown",
    7: "Trauma Center",
    8: "Unknown",
}

# held-out patients for model evaluation; fixed seed so everyone gets the same split
TEST_SIZE = 0.2
RANDOM_STATE = 42


def group_diagnosis(code):
    """Map an ICD-9 code to a broad category (groups from Strack et al. 2014)."""
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code.startswith("250"):
        return "Diabetes"
    if code[0] in ("V", "E"):
        return "Other"
    value = float(code)
    if 390 <= value <= 459 or value == 785:
        return "Circulatory"
    if 460 <= value <= 519 or value == 786:
        return "Respiratory"
    if 520 <= value <= 579 or value == 787:
        return "Digestive"
    if 800 <= value <= 999:
        return "Injury"
    if 710 <= value <= 739:
        return "Musculoskeletal"
    if 580 <= value <= 629 or value == 788:
        return "Genitourinary"
    if 140 <= value <= 239:
        return "Neoplasms"
    return "Other"


def drop_columns(df, columns=DROP_COLUMNS):
    """Drop the mostly-missing columns that exist in df."""
    present = [c for c in columns if c in df.columns]
    logger.debug(f"Dropping columns: {present}")
    return df.drop(columns=present)


def remove_expired_or_hospice(df):
    """Remove encounters where the patient died or was discharged to hospice."""
    before = len(df)
    df = df[~df["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE)]
    logger.debug(f"Removed {before - len(df)} expired/hospice encounters")
    return df


def keep_first_encounter(df):
    """Keep one encounter per patient (lowest encounter_id) so a patient can't be in train and test."""
    before = len(df)
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    logger.debug(f"Removed {before - len(df)} repeat encounters")
    return df


def clean_data(df):
    """Clean the raw encounters and add the columns the app uses."""
    rows_before = len(df)
    df = df.copy()

    df = drop_columns(df)
    df = remove_expired_or_hospice(df)
    df = df[df["gender"] != "Unknown/Invalid"]
    df = keep_first_encounter(df)

    df["race"] = df["race"].fillna("Unknown")
    df["medical_specialty"] = df["medical_specialty"].fillna("Unknown")

    # "[70-80)" -> "70-80"
    df["age_group"] = df["age"].str.strip("[)")
    df["admission_type"] = df["admission_type_id"].map(ADMISSION_TYPES).fillna("Unknown")
    df["diag_1_group"] = df["diag_1"].apply(group_diagnosis)
    df["readmitted_30"] = (df["readmitted"] == "<30").astype(int)

    # sqlite column names can't have "-"
    df.columns = [c.replace("-", "_") for c in df.columns]

    logger.info(f"Cleaning kept {len(df)} of {rows_before} rows")
    return df


def assign_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Add a 'split' column ("train"/"test"), stratified on readmitted_30.

    The split is stored in the database so model training (train rows) and
    model evaluation (test rows) always use the same patients. Rows are already
    one per patient, so no patient can appear in both.
    """
    df = df.copy()
    labels = df["readmitted_30"]
    # stratify needs at least 2 rows of each class (tiny test fixtures may not have that)
    stratify = labels if labels.value_counts().min() >= 2 and labels.nunique() == 2 else None
    _, test_index = train_test_split(
        df.index, test_size=test_size, random_state=random_state, stratify=stratify
    )
    df["split"] = "train"
    df.loc[test_index, "split"] = "test"
    logger.info(f"Split: {(df['split'] == 'train').sum()} train, {(df['split'] == 'test').sum()} test")
    return df


def process_data(df):
    """Full pipeline used by build_db.py and /upload: clean, then assign the train/test split."""
    return assign_split(clean_data(df))


def create_cleaning_report(df_before, df_after):
    """Summarize what cleaning did (row/column counts from the MP3 report, plus the target rate)."""
    report = {
        "rows_before": len(df_before),
        "rows_after": len(df_after),
        "rows_removed": len(df_before) - len(df_after),
        "columns_before": len(df_before.columns),
        "columns_after": len(df_after.columns),
        "readmission_rate_30": round(float(df_after["readmitted_30"].mean()), 4),
    }
    if "split" in df_after.columns:
        report["test_rows"] = int((df_after["split"] == "test").sum())
    return report
