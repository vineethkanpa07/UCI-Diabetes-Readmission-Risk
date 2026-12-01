import pandas as pd
import pytest

from data_pipeline import (
    assign_split,
    clean_data,
    group_diagnosis,
    keep_first_encounter,
    load_raw,
    process_data,
    remove_expired_or_hospice,
    validate_dataframe,
)
from data_pipeline.data_processor import EXPIRED_OR_HOSPICE
from tests.conftest import SAMPLE


@pytest.fixture
def raw():
    return validate_dataframe(load_raw(SAMPLE))


def test_group_diagnosis():
    assert group_diagnosis("250.13") == "Diabetes"
    assert group_diagnosis("428") == "Circulatory"
    assert group_diagnosis("786") == "Respiratory"
    assert group_diagnosis("V57") == "Other"
    assert group_diagnosis("E909") == "Other"
    assert group_diagnosis(None) == "Missing"


def test_load_raw_question_mark_is_missing_but_none_is_kept(tmp_path):
    path = tmp_path / "tiny.csv"
    path.write_text("race,A1Cresult\n?,None\nCaucasian,>7\n")
    df = load_raw(path)
    assert pd.isna(df.loc[0, "race"])
    # "None" means "test not done" in this dataset, not missing
    assert df.loc[0, "A1Cresult"] == "None"


def test_remove_expired_or_hospice():
    df = pd.DataFrame({"discharge_disposition_id": [1, 11, 13, 14, 19, 20, 21, 3]})
    kept = remove_expired_or_hospice(df)
    assert kept["discharge_disposition_id"].tolist() == [1, 3]


def test_keep_first_encounter_per_patient():
    df = pd.DataFrame({
        "encounter_id": [30, 10, 20, 40],
        "patient_nbr": [1, 1, 2, 1],
    })
    kept = keep_first_encounter(df)
    assert kept["patient_nbr"].is_unique
    assert sorted(kept["encounter_id"]) == [10, 20]


def test_clean_data(raw):
    cleaned = clean_data(raw)

    assert cleaned["patient_nbr"].is_unique
    assert not cleaned["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE).any()
    assert "Unknown/Invalid" not in cleaned["gender"].values
    assert "weight" not in cleaned.columns
    assert set(cleaned["readmitted_30"].unique()) <= {0, 1}
    assert cleaned["race"].notna().all()
    # "None" means test not done, it should not become missing
    assert cleaned["A1Cresult"].notna().all()
    assert not cleaned["age_group"].str.contains(r"[\[\)]").any()
    assert cleaned["admission_type"].notna().all()


def test_validate_rejects_missing_column(raw):
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataframe(raw.drop(columns=["readmitted"]))


def test_validate_rejects_bad_target(raw):
    bad = raw.copy()
    bad.loc[bad.index[0], "readmitted"] = "maybe"
    with pytest.raises(ValueError, match="Unexpected readmitted values"):
        validate_dataframe(bad)


def test_validate_drops_non_numeric_and_negative_rows(raw):
    bad = raw.copy().astype({"time_in_hospital": object})
    bad.loc[bad.index[0], "time_in_hospital"] = "lots"
    bad.loc[bad.index[1], "num_medications"] = -3
    valid = validate_dataframe(bad)
    assert len(valid) == len(raw) - 2
    assert pd.api.types.is_numeric_dtype(valid["time_in_hospital"])


def test_split_is_deterministic_and_covers_every_row(raw):
    cleaned = clean_data(raw)
    first = assign_split(cleaned)
    second = assign_split(cleaned)

    assert set(first["split"]) == {"train", "test"}
    assert first["split"].equals(second["split"])
    assert (first["split"] == "test").mean() == pytest.approx(0.2, abs=0.05)


def test_process_data_has_split_and_one_row_per_patient(raw):
    processed = process_data(raw)
    assert "split" in processed.columns
    assert processed["patient_nbr"].is_unique
