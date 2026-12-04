"""Load, check and clean the UCI diabetes data."""
import logging

import pandas as pd

logger = logging.getLogger(__name__)

RAW_CSV = "data/raw/diabetic_data.csv"
MAPPING_CSV = "data/raw/IDS_mapping.csv"

REQUIRED_COLUMNS = [
    "encounter_id", "patient_nbr", "race", "gender", "age",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient",
    "diag_1", "number_diagnoses", "A1Cresult", "insulin", "change",
    "diabetesMed", "readmitted",
]

# discharge_disposition_id values for patients who died or went to hospice.
# they can't be readmitted, so they are removed (see IDS_mapping.csv)
EXPIRED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]


def read_csv(source):
    """Read the encounters CSV (a path or file-like object).

    "?" means missing. keep_default_na=False stops pandas from turning the
    real value "None" (A1Cresult = test not done) into a missing value.
    """
    return pd.read_csv(source, na_values=["?", ""], keep_default_na=False, low_memory=False)


def load_raw(filepath=RAW_CSV):
    df = read_csv(filepath)
    logger.info(f"Loaded {filepath} ({len(df)} rows)")
    return df


def load_id_mapping(filepath=MAPPING_CSV):
    """Read IDS_mapping.csv into {column: {id: description}}.

    The file is 3 small tables stacked on top of each other, each one
    starting with a "<column>,description" line.
    """
    mapping = {}
    current = None
    with open(filepath) as f:
        for line in f:
            key, _, value = line.strip().partition(",")
            if not key:
                continue
            if value == "description":
                current = key
                mapping[current] = {}
            elif current:
                mapping[current][key] = value.strip().strip('"')
    return mapping


def validate_dataframe(df):
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    bad = set(df["readmitted"].dropna()) - {"NO", ">30", "<30"}
    if bad:
        raise ValueError(f"Unexpected readmitted values: {bad}")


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
    df = df.drop(columns=["weight", "payer_code"], errors="ignore")  # mostly missing
    df = df[~df["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE)]
    df = df[df["gender"] != "Unknown/Invalid"]

    # one visit per patient, so the same person isn't in both train and test
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first").copy()

    df["race"] = df["race"].fillna("Unknown")
    df["medical_specialty"] = df["medical_specialty"].fillna("Unknown")
    df["age_group"] = df["age"].str.strip("[)")          # "[70-80)" -> "70-80"
    df["diag_1_group"] = df["diag_1"].apply(group_diagnosis)
    df["readmitted_30"] = (df["readmitted"] == "<30").astype(int)

    df.columns = [c.replace("-", "_") for c in df.columns]  # sqlite can't use "-"
    return df


def cleaning_report(before, after):
    return {
        "rows_before": len(before),
        "rows_after": len(after),
        "rows_removed": len(before) - len(after),
        "readmission_rate_30": round(float(after["readmitted_30"].mean()), 4),
    }
