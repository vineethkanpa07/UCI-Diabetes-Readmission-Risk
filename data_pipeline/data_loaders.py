import logging

import pandas as pd

logger = logging.getLogger(__name__)

RAW_CSV = "data/raw/diabetic_data.csv"


def load_raw(filepath=RAW_CSV):
    """Load the raw encounters CSV.

    Missing values are stored as "?" in this dataset. keep_default_na=False
    stops pandas from turning the real value "None" (used in A1Cresult and
    max_glu_serum to mean "test not done") into NaN.
    """
    df = pd.read_csv(filepath, na_values=["?", ""], keep_default_na=False, low_memory=False)
    logger.info(f"Loaded {filepath} ({len(df)} rows, {len(df.columns)} columns)")
    return df


MAPPING_CSV = "data/raw/IDS_mapping.csv"


def load_id_mapping(filepath=MAPPING_CSV):
    """Read IDS_mapping.csv into {column: {id: description}}.

    The file is 3 small tables stacked on top of each other, each starting
    with a "<column>,description" header line and separated by a "," line.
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
