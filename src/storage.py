import logging

import pandas as pd

from .database import get_connection

logger = logging.getLogger(__name__)

TABLE = "encounters"

# filters allowed on /cohort -> column in the table
COHORT_FILTERS = {
    "age_group": "age_group",
    "admission_type": "admission_type_id",
    "gender": "gender",
    "race": "race",
    "diag_group": "diag_1_group",
}


class PatientStorage:
    def __init__(self, db_path="data/diabetes.db"):
        self.db_path = db_path

    def save(self, df):
        """Replace the encounters table with the cleaned data."""
        conn = get_connection(self.db_path)
        try:
            df.to_sql(TABLE, conn, if_exists="replace", index=False)
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_encounter ON {TABLE} (encounter_id)")
            conn.commit()
            logger.info(f"Saved {len(df)} encounters")
        finally:
            conn.close()

    def has_data(self):
        conn = get_connection(self.db_path)
        try:
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (TABLE,)
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def count(self):
        if not self.has_data():
            return 0
        conn = get_connection(self.db_path)
        try:
            return conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
        finally:
            conn.close()

    def get_patients(self, limit=20):
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(
                f"SELECT * FROM {TABLE} ORDER BY encounter_id LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_patient(self, encounter_id):
        conn = get_connection(self.db_path)
        try:
            row = conn.execute(
                f"SELECT * FROM {TABLE} WHERE encounter_id = ?", (encounter_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_dataframe(self):
        conn = get_connection(self.db_path)
        try:
            return pd.read_sql(f"SELECT * FROM {TABLE}", conn)
        finally:
            conn.close()

    def cohort_stats(self, filters):
        """Return size and 30-day readmission rate for patients matching filters.

        filters: dict of COHORT_FILTERS keys -> value (None values are ignored)
        """
        where = []
        params = []
        for key, value in filters.items():
            if value is None:
                continue
            if key == "prior_inpatient":
                # true = had at least one inpatient visit in the year before
                where.append("number_inpatient > 0" if value else "number_inpatient = 0")
                continue
            if key not in COHORT_FILTERS:
                raise ValueError(f"Unsupported filter: {key}")
            where.append(f"{COHORT_FILTERS[key]} = ?")
            params.append(value)

        sql = f"SELECT COUNT(*) AS n, AVG(readmitted_30) AS rate FROM {TABLE}"
        if where:
            sql += " WHERE " + " AND ".join(where)

        conn = get_connection(self.db_path)
        try:
            cohort = conn.execute(sql, params).fetchone()
            overall = conn.execute(
                f"SELECT AVG(readmitted_30) AS rate FROM {TABLE}"
            ).fetchone()
            return {
                "cohort_size": cohort["n"],
                "cohort_readmission_rate": round(cohort["rate"] or 0, 4),
                "overall_readmission_rate": round(overall["rate"] or 0, 4),
            }
        finally:
            conn.close()
