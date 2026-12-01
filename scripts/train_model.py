"""Train the risk model from the encounters stored in SQLite.

Run from the repo root after scripts/build_db.py:
    python scripts/train_model.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import PatientStorage, setup_logging
from src.risk_model import train


def main():
    setup_logging()
    storage = PatientStorage()
    if not storage.has_data():
        print(f"No encounters in {storage.db_path}; run python scripts/build_db.py first")
        sys.exit(1)

    print(json.dumps(train(storage.get_dataframe()), indent=2))


if __name__ == "__main__":
    main()
