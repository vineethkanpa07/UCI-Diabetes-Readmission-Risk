import sqlite3
from pathlib import Path

TABLE = "encounters"


def get_connection(db_path):
    """Return a fresh connection with rows accessible by column name."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database(db_path):
    """Create an empty encounters table if it does not exist.

    The real columns are created by EncounterStorage.save, because processing
    can drop columns (weight, payer_code) or add them (readmitted_30).
    """
    conn = get_connection(db_path)
    try:
        conn.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (id INTEGER PRIMARY KEY)")
        conn.commit()
    finally:
        conn.close()
