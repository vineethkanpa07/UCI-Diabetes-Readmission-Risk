"""Clean the raw data, load it into SQLite, and train the risk model.

Run from the repo root after scripts/download_data.py:
    python scripts/train_model.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_pipeline import clean_data, create_cleaning_report, load_raw, validate_dataframe
from src import PatientStorage, setup_logging
from src.risk_model import train


def main():
    setup_logging()
    raw = load_raw()
    validate_dataframe(raw)
    cleaned = clean_data(raw)
    print(json.dumps(create_cleaning_report(raw, cleaned), indent=2))

    PatientStorage().save(cleaned)
    print(json.dumps(train(cleaned), indent=2))


if __name__ == "__main__":
    main()
