import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

RAW_CSV = Path(__file__).resolve().parent.parent / "data" / "raw" / "diabetic_data.csv"


def load_raw(filepath=RAW_CSV):
    """Load the raw encounters CSV.

    Missing values are stored as "?" in this dataset. keep_default_na=False
    stops pandas from turning the real value "None" (used in A1Cresult and
    max_glu_serum to mean "test not done") into NaN.
    """
    df = pd.read_csv(filepath, na_values=["?", ""], keep_default_na=False, low_memory=False)
    logger.info(f"Loaded {filepath} ({len(df)} rows, {len(df.columns)} columns)")
    return df
