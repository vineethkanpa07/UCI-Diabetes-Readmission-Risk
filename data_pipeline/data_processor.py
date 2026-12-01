import logging

import pandas as pd

logger = logging.getLogger(__name__)

# columns that are mostly missing (weight ~97%, payer_code ~40%)
DROP_COLUMNS = ["weight", "payer_code"]

# discharge_disposition_id values for expired or hospice patients.
# they can't be readmitted, so they are removed (see IDs_mapping.csv)
EXPIRED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]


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


def clean_data(df):
    """Clean the raw encounters and add the columns the app uses."""
    rows_before = len(df)
    df = df.copy()

    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    df = df[~df["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE)]
    df = df[df["gender"] != "Unknown/Invalid"]

    # keep one encounter per patient so the same person isn't in train and test
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")

    df["race"] = df["race"].fillna("Unknown")
    df["medical_specialty"] = df["medical_specialty"].fillna("Unknown")

    # "[70-80)" -> "70-80"
    df["age_group"] = df["age"].str.strip("[)")
    df["diag_1_group"] = df["diag_1"].apply(group_diagnosis)
    df["readmitted_30"] = (df["readmitted"] == "<30").astype(int)

    # sqlite column names can't have "-"
    df.columns = [c.replace("-", "_") for c in df.columns]

    logger.info(f"Cleaning kept {len(df)} of {rows_before} rows")
    return df


def create_cleaning_report(df_before, df_after):
    """Summarize what cleaning did."""
    return {
        "rows_before": len(df_before),
        "rows_after": len(df_after),
        "rows_removed": len(df_before) - len(df_after),
        "readmission_rate_30": round(float(df_after["readmitted_30"].mean()), 4),
    }
