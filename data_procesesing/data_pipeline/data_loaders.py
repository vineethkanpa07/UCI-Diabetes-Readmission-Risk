# data_loaders.py
from pathlib import Path

import logging
import pandas as pd
import json


# Do not call logging.basicConfig() here.
# Use the logging configuration from Part 1.
logger = logging.getLogger(__name__)


def load_csv(filepath):
    """Load a CSV file into a DataFrame."""
    df = pd.read_csv(filepath)
    logger.info(f"Loaded CSV file: {filepath} ({len(df)} rows)")
    return df


def read_encounters_csv(source):
    """Read diabetic_data.csv (a path or file-like object) into a DataFrame.

    The dataset marks missing values with "?". keep_default_na=False stops
    pandas from turning the real value "None" (A1Cresult and max_glu_serum use
    it to mean "test not done") into a missing value.

    Diagnosis codes are ICD-9 codes, so they are read as text: a small file
    with no V/E codes would otherwise turn "427" into the number 427.0.
    """
    diag_as_text = {col: str for col in ["diag_1", "diag_2", "diag_3"]}
    df = pd.read_csv(
        source, na_values=["?", ""], keep_default_na=False, low_memory=False, dtype=diag_as_text
    )
    logger.info(f"Loaded encounters CSV ({len(df)} rows, {len(df.columns)} columns)")
    return df


def load_json(filepath):
    """Load a JSON file into a Python object (dict or list)."""
    with open(filepath, "r") as f:
        data = json.load(f)
    logger.info(f"Loaded JSON file: {filepath}")
    return data

def load_yaml(filepath):
    """Load a YAML file into a Python object."""
    import yaml  # only needed here; the API never loads YAML

    with open(filepath, "r") as f:
        config = yaml.safe_load(f)
    logger.info(f"Loaded YAML file: {filepath}")
    return config


def load_data(filepath):
    """Load a file based on its extension."""
    path = Path(filepath)
    ext = path.suffix.lower()

    if ext == ".csv":
        return load_csv(path)
    elif ext == ".json":
        return load_json(path)
    elif ext == ".yaml":
        return load_yaml(path)
    else:
        logger.error(f"Unsupported file format: {ext}")
        raise ValueError(f"Unsupported file format: {ext}")
    

