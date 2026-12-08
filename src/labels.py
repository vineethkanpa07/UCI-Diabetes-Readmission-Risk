import csv
from pathlib import Path

MAPPING_CSV = Path(__file__).resolve().parent.parent / "data" / "raw" / "IDS_mapping.csv"

# The id columns that IDS_mapping.csv explains.
ID_COLUMNS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]


def load_id_labels(path=MAPPING_CSV):
    """Read IDS_mapping.csv into {column: {id: description}}.

    The file is 3 small tables stacked on top of each other. Each one starts
    with a "<column>,description" line, and they are separated by "," lines.
    Some descriptions have commas in them, so csv.reader is used instead of
    splitting on ",".
    """
    labels = {}
    current = None
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 2 or not row[0].strip():
                continue  # the "," lines between the tables
            key = row[0].strip()
            description = row[1].strip()
            if description == "description":
                current = key
                labels[current] = {}
            elif current is not None:
                labels[current][key] = description
    return labels


def id_label(labels, column, value):
    """Return the readable name for an id, e.g. admission_type_id 1 -> "Emergency"."""
    if value is None:
        return None
    return labels.get(column, {}).get(str(value), f"Unknown ({value})")
