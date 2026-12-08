import logging
import sqlite3

import pandas as pd

from .database import TABLE, get_connection, initialize_database

logger = logging.getLogger(__name__)

# The 50 columns of diabetic_data.csv, with "-" replaced by "_"
# (e.g. glyburide-metformin -> glyburide_metformin) so they are valid SQL names.
ENCOUNTER_COLUMNS = [
    "encounter_id", "patient_nbr", "race", "gender", "age", "weight",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "time_in_hospital", "payer_code", "medical_specialty",
    "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient",
    "diag_1", "diag_2", "diag_3", "number_diagnoses",
    "max_glu_serum", "A1Cresult",
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide_metformin",
    "glipizide_metformin", "glimepiride_pioglitazone", "metformin_rosiglitazone",
    "metformin_pioglitazone", "change", "diabetesMed", "readmitted",
]

NUMERIC_COLUMNS = [
    "encounter_id", "patient_nbr",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]


# The columns /encounters/lookup shows for each patient in the pick list.
LOOKUP_COLUMNS = [
    "encounter_id", "age", "gender", "admission_type_id", "number_inpatient", "readmitted",
]

PRIOR_INPATIENT_SQL = {
    "0": '"number_inpatient" = 0',
    "1": '"number_inpatient" = 1',
    "2+": '"number_inpatient" >= 2',
}


def round_rate(rate):
    """Round a rate to 4 decimals, keeping None (no matching rows) as None."""
    return None if rate is None else round(rate, 4)


def normalize_columns(columns):
    """Replace "-" with "_" so every column name works in SQL."""
    return [str(c).replace("-", "_") for c in columns]


def sql_type(series):
    """Pick the SQLite type for a pandas column."""
    if pd.api.types.is_integer_dtype(series) or pd.api.types.is_bool_dtype(series):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series):
        return "REAL"
    return "TEXT"


class EncounterStorage:
    def __init__(self, db_path="data/diabetes.db"):
        self.db_path = db_path
        initialize_database(self.db_path)

    def columns(self):
        """Return the stored data columns (without id), in table order."""
        connection = get_connection(self.db_path)
        try:
            rows = connection.execute(f"PRAGMA table_info({TABLE})").fetchall()
            return [row["name"] for row in rows if row["name"] != "id"]
        finally:
            connection.close()

    def check_columns(self, columns):
        """Raise ValueError unless every column exists in the stored table.

        Column names are put into SQL text, so only names from the table
        itself are allowed.
        """
        if not columns:
            logger.error("Select at least one column")
            raise ValueError("Select at least one column")
        stored = self.columns()
        for column in columns:
            if column not in stored:
                logger.error(f"Unsupported column: {column}")
                raise ValueError(f"Unsupported column: {column}")

    def save(self, df):
        """Replace the table with df in one transaction; id restarts at 1."""
        df = df.copy()
        df.columns = normalize_columns(df.columns)
        column_defs = ", ".join(f'"{col}" {sql_type(df[col])}' for col in df.columns)
        quoted = ", ".join(f'"{col}"' for col in df.columns)
        placeholders = ", ".join("?" for _ in df.columns)

        data = df.astype(object)
        data = data.where(pd.notna(data), None)
        rows = data.values.tolist()

        connection = get_connection(self.db_path)
        try:
            connection.execute(f"DROP TABLE IF EXISTS {TABLE}")
            connection.execute(f"CREATE TABLE {TABLE} (id INTEGER PRIMARY KEY, {column_defs})")
            connection.executemany(
                f"INSERT INTO {TABLE} ({quoted}) VALUES ({placeholders})", rows
            )
            connection.commit()
            logger.debug(f"Saved {len(rows)} encounters with {len(df.columns)} columns")
        except sqlite3.Error:
            connection.rollback()
            raise
        finally:
            connection.close()

    def get(self):
        """Return all stored encounters as a DataFrame (no id), ordered by id."""
        columns = self.columns()
        if not columns:
            return pd.DataFrame()
        quoted = ", ".join(f'"{c}"' for c in columns)
        connection = get_connection(self.db_path)
        try:
            return pd.read_sql(f"SELECT {quoted} FROM {TABLE} ORDER BY id", connection)
        finally:
            connection.close()

    def select_columns(self, columns, limit=5):
        """Return id plus the requested columns, ordered by id."""
        self.check_columns(columns)
        selected = ", ".join(["id"] + [f'"{c}"' for c in columns])
        connection = get_connection(self.db_path)
        try:
            rows = connection.execute(
                f"SELECT {selected} FROM {TABLE} ORDER BY id LIMIT ?", (limit,)
            ).fetchall()
            results = [dict(row) for row in rows]
            logger.debug(f"Selected {len(results)} rows with columns {columns}")
            return results
        finally:
            connection.close()

    def count_encounters(self):
        """Return the number of stored encounters using SQL COUNT(*)."""
        connection = get_connection(self.db_path)
        try:
            return connection.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
        finally:
            connection.close()

    def query_encounters(self, columns, filters, limit):
        """Return selected fields from encounters matching every filter.

        filters: dict of column -> value; None values are ignored.
        """
        self.check_columns(columns)
        active = {k: v for k, v in filters.items() if v is not None}
        if active:
            self.check_columns(list(active))

        selected = ", ".join(["id"] + [f'"{c}"' for c in columns])
        sql = f"SELECT {selected} FROM {TABLE}"
        if active:
            sql += " WHERE " + " AND ".join(f'"{c}" = ?' for c in active)
        sql += " ORDER BY id LIMIT ?"

        connection = get_connection(self.db_path)
        try:
            rows = connection.execute(sql, [*active.values(), limit]).fetchall()
            results = [dict(row) for row in rows]
            logger.debug(f"Queried {columns} with {active}, returned {len(results)} rows")
            return results
        finally:
            connection.close()

    def get_encounter(self, encounter_id):
        """Return one stored encounter as a dict, or None if it isn't stored."""
        if "encounter_id" not in self.columns():
            return None
        connection = get_connection(self.db_path)
        try:
            row = connection.execute(
                f'SELECT * FROM {TABLE} WHERE "encounter_id" = ?', (encounter_id,)
            ).fetchone()
        finally:
            connection.close()

        if row is None:
            return None
        encounter = dict(row)
        encounter.pop("id")  # the table's row number, not part of the data
        return encounter

    def lookup_encounters(self, age=None, gender=None, admission_type_id=None,
                          prior_inpatient=None, readmitted=None):
        """Return a short summary of every encounter matching the filters.

        Filters left as None are ignored. prior_inpatient is a bucket: "0", "1"
        or "2+" (same as /cohort). Rows are ordered by encounter_id. There is
        no limit here because main.py may still drop rows (test set only)
        before cutting the list down.
        """
        where = []
        params = []
        if age is not None:
            where.append('"age" = ?')
            params.append(age)
        if gender is not None:
            where.append('"gender" = ?')
            params.append(gender)
        if admission_type_id is not None:
            where.append('"admission_type_id" = ?')
            params.append(admission_type_id)
        if readmitted is not None:
            where.append('"readmitted" = ?')
            params.append(readmitted)
        if prior_inpatient is not None:
            where.append(PRIOR_INPATIENT_SQL[prior_inpatient])

        selected = ", ".join(f'"{c}"' for c in LOOKUP_COLUMNS)
        sql = f"SELECT {selected} FROM {TABLE}"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += ' ORDER BY "encounter_id"'

        connection = get_connection(self.db_path)
        try:
            rows = connection.execute(sql, params).fetchall()
        finally:
            connection.close()

        logger.debug(f"Lookup {where} {params}: {len(rows)} encounters")
        return [dict(row) for row in rows]

    def cohort_stats(self, age=None, admission_type_id=None, prior_inpatient=None, gender=None):
        """Size and 30-day readmission rate of the encounters matching the filters.

        Filters left as None are ignored. prior_inpatient is a bucket: "0", "1"
        or "2+". Needs processed data (the readmitted_30 column).
        Rates are None when no encounter matches.
        """
        where = []
        params = []
        if age is not None:
            where.append('"age" = ?')
            params.append(age)
        if admission_type_id is not None:
            where.append('"admission_type_id" = ?')
            params.append(admission_type_id)
        if gender is not None:
            where.append('"gender" = ?')
            params.append(gender)
        if prior_inpatient is not None:
            where.append(PRIOR_INPATIENT_SQL[prior_inpatient])

        cohort_sql = f'SELECT COUNT(*) AS n, AVG("readmitted_30") AS rate FROM {TABLE}'
        if where:
            cohort_sql += " WHERE " + " AND ".join(where)
        overall_sql = f'SELECT AVG("readmitted_30") AS rate FROM {TABLE}'

        connection = get_connection(self.db_path)
        try:
            cohort = connection.execute(cohort_sql, params).fetchone()
            overall = connection.execute(overall_sql).fetchone()
        finally:
            connection.close()

        logger.debug(f"Cohort {where} {params}: {cohort['n']} encounters")
        return {
            "cohort_size": cohort["n"],
            "cohort_readmission_rate": round_rate(cohort["rate"]),
            "overall_readmission_rate": round_rate(overall["rate"]),
        }
