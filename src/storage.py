import logging

import pandas as pd

from .database import get_connection

logger = logging.getLogger(__name__)


class PatientStorage:
    def __init__(self, db_path="data/diabetes.db"):
        self.db_path = db_path

    def query(self, sql, params=()):
        """Run a SELECT and return the rows as a list of dicts."""
        conn = get_connection(self.db_path)
        try:
            return [dict(row) for row in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def save(self, df):
        """Replace all stored encounters with df."""
        conn = get_connection(self.db_path)
        try:
            df.to_sql("encounters", conn, if_exists="replace", index=False)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_encounter ON encounters (encounter_id)")
            conn.commit()
        finally:
            conn.close()
        logger.info(f"Saved {len(df)} encounters")

    def has_data(self):
        return bool(self.query(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='encounters'"
        ))

    def count(self):
        return self.query("SELECT COUNT(*) AS n FROM encounters")[0]["n"]

    def get_patients(self, limit=20):
        return self.query("SELECT * FROM encounters ORDER BY encounter_id LIMIT ?", (limit,))

    def get_patient(self, encounter_id):
        rows = self.query("SELECT * FROM encounters WHERE encounter_id = ?", (encounter_id,))
        return rows[0] if rows else None

    def get_dataframe(self):
        return pd.DataFrame(self.query("SELECT * FROM encounters"))

    def cohort_stats(self, age_group=None, admission_type=None, prior_inpatient=None,
                     gender=None, diag_group=None):
        """Size and 30-day readmission rate of patients matching the filters.

        Filters left as None are ignored.
        """
        where = ["1 = 1"]
        params = []
        if age_group is not None:
            where.append("age_group = ?")
            params.append(age_group)
        if admission_type is not None:
            where.append("admission_type_id = ?")
            params.append(admission_type)
        if gender is not None:
            where.append("gender = ?")
            params.append(gender)
        if diag_group is not None:
            where.append("diag_1_group = ?")
            params.append(diag_group)
        if prior_inpatient is not None:
            # had at least one hospital stay in the year before
            where.append("number_inpatient > 0" if prior_inpatient else "number_inpatient = 0")

        cohort = self.query(
            "SELECT COUNT(*) AS n, AVG(readmitted_30) AS rate FROM encounters "
            "WHERE " + " AND ".join(where),
            params,
        )[0]
        overall = self.query("SELECT AVG(readmitted_30) AS rate FROM encounters")[0]
        return {
            "cohort_size": cohort["n"],
            "cohort_readmission_rate": round(cohort["rate"] or 0, 4),
            "overall_readmission_rate": round(overall["rate"] or 0, 4),
        }
