"""Clean the raw data and load it into SQLite (data/diabetes.db).

Run from the repo root (after scripts/download_data.py if data/raw/ is empty):
    python scripts/build_db.py

This is all you need for features that only read the encounters table.
scripts/train_model.py reads the database this script builds.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_pipeline import create_cleaning_report, load_raw, process_data, validate_dataframe
from data_pipeline.data_loaders import RAW_CSV
from src import PatientStorage, setup_logging


def main():
    setup_logging()
    if not Path(RAW_CSV).is_file():
        print(f"{RAW_CSV} not found; run python scripts/download_data.py first")
        sys.exit(1)

    raw = load_raw()
    valid = validate_dataframe(raw)
    processed = process_data(valid)
    print(json.dumps(create_cleaning_report(raw, processed), indent=2))

    storage = PatientStorage()
    storage.save(processed)
    print(f"Saved {storage.count()} encounters to {storage.db_path}")


if __name__ == "__main__":
    main()
