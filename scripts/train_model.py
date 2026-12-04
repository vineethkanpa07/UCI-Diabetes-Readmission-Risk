"""Clean the data, load it into SQLite, train the model and export it.

Run from the repo root:
    python scripts/train_model.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_pipeline import clean_data, cleaning_report, load_raw, validate_dataframe
from scripts.export_model import export
from src import PatientStorage, setup_logging
from src.risk_model import train

setup_logging()
raw = load_raw()
validate_dataframe(raw)
cleaned = clean_data(raw)
print(json.dumps(cleaning_report(raw, cleaned), indent=2))

PatientStorage().save(cleaned)
results = train(cleaned)
print(json.dumps(results, indent=2))
export(results)
