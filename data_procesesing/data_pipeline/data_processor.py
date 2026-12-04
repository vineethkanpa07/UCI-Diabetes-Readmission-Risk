# data_processor.py
import logging
import pandas as pd

logger = logging.getLogger(__name__)


def drop_columns(df, columns):
    """Drop the listed columns that exist in df."""
    present = [col for col in columns if col in df.columns]
    df = df.drop(columns=present)
    logger.debug(f"Dropped columns: {present}")
    return df


def exclude_discharge_ids(df, discharge_ids):
    """Remove encounters whose discharge_disposition_id is in discharge_ids."""
    og = len(df)
    df = df[~df["discharge_disposition_id"].isin(discharge_ids)]
    logger.debug(f"{og - len(df)} rows removed by discharge disposition.")
    return df


def keep_first_encounter(df):
    """Keep each patient's first encounter (lowest encounter_id).

    Repeat visits by the same patient are not independent, and would let one
    patient appear in both a training and a test set.
    """
    og = len(df)
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    logger.debug(f"{og - len(df)} repeat encounters removed.")
    return df


def remove_duplicates(df):
    """Remove duplicate rows."""
    og = len(df)
    df = df.drop_duplicates()
    logger.debug(f"{og - len(df)} rows removed.")
    return df


def handle_missing(df, axis="rows", fill_value=None):
    """Fill or drop missing values.

    If fill_value is given, missing values in text columns are replaced by it
    (numeric columns are left alone). Then any rows or columns that still
    contain missing values are dropped.
    """
    if fill_value is not None:
        text_columns = df.select_dtypes(exclude="number").columns
        filled = int(df[text_columns].isna().sum().sum())
        df = df.copy()
        df[text_columns] = df[text_columns].fillna(fill_value)
        logger.debug(f"Filled {filled} missing text values with {fill_value!r}.")

    if axis == "rows":
        og = len(df)
        df = df.dropna()
        logger.debug(f"{og - len(df)} rows removed.")
    elif axis == "columns":
        og = len(df.columns)
        df = df.dropna(axis=1)
        logger.debug(f"{og - len(df.columns)} columns removed.")
    else:
        logger.error(f"{axis} is an unsupported axis.")
        raise ValueError(f"{axis} is an unsupported axis.")
    return df


def remove_outliers(df, columns, method, threshold):
    """Remove outliers from the specified numeric columns."""
    og = len(df)

    for col in columns:
        if col not in df.columns:
            logger.warning(f"Column {col} not found. Skipping.")
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            logger.warning(f"Column {col} is not numeric. Skipping.")
            continue

        values = df[col]
        if method == "iqr":
            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - threshold * iqr
            upper_bound = q3 + threshold * iqr
            outlier_row = (values < lower_bound) | (values > upper_bound)
        elif method == "zscore":
            z = (values - values.mean()) / values.std()
            outlier_row = z.abs() > threshold
        else:
            logger.error(f"Method {method} is not accepted.")
            raise ValueError(f"Method {method} is not accepted.")
        df = df[~outlier_row]

    logger.debug(f"Method used: {method}, Threshold: {threshold}, {og - len(df)} rows removed.")
    return df


def add_target(df):
    """Add readmitted_30: 1 if readmitted within 30 days ("<30"), else 0."""
    df = df.copy()
    df["readmitted_30"] = (df["readmitted"] == "<30").astype(int)
    return df


def process_data(df, config):
    """Apply the processing steps enabled in the configuration."""
    processing = config["processing"]

    if processing["drop_columns"]:
        df = drop_columns(df, processing["drop_columns"])

    if processing["exclude_discharge_ids"]:
        df = exclude_discharge_ids(df, processing["exclude_discharge_ids"])

    if processing["first_encounter_only"]:
        df = keep_first_encounter(df)

    if processing["remove_duplicates"]:
        df = remove_duplicates(df)

    missing = processing["missing"]
    if missing["enabled"]:
        df = handle_missing(df, missing["axis"], missing["fill_value"])

    outliers = processing["outliers"]
    if outliers["enabled"]:
        df = remove_outliers(df, outliers["columns"], outliers["method"], outliers["threshold"])

    if processing["add_target"]:
        df = add_target(df)

    return df


def create_cleaning_report(df_before, df_after):
    """Return a dictionary summarizing the cleaning results."""
    cleaning_report = {
        "rows_before": len(df_before),
        "rows_after": len(df_after),
        "rows_removed": len(df_before) - len(df_after),
        "columns_before": len(df_before.columns),
        "columns_after": len(df_after.columns),
        "columns_removed": len(set(df_before.columns) - set(df_after.columns)),
        "columns_added": len(set(df_after.columns) - set(df_before.columns)),
    }
    if "readmitted_30" in df_after.columns and len(df_after) > 0:
        cleaning_report["readmission_rate_30"] = round(float(df_after["readmitted_30"].mean()), 4)
    return cleaning_report
