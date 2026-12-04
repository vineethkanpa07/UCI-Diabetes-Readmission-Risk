from data_pipeline import clean_data, group_diagnosis, load_raw, validate_dataframe
from tests.conftest import SAMPLE


def test_group_diagnosis():
    assert group_diagnosis("250.13") == "Diabetes"
    assert group_diagnosis("428") == "Circulatory"
    assert group_diagnosis("V57") == "Other"
    assert group_diagnosis(None) == "Missing"


def test_clean_data():
    raw = load_raw(SAMPLE)
    validate_dataframe(raw)
    cleaned = clean_data(raw)

    assert cleaned["patient_nbr"].is_unique
    assert not cleaned["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21]).any()
    assert "Unknown/Invalid" not in cleaned["gender"].values
    assert set(cleaned["readmitted_30"].unique()) <= {0, 1}
    # "None" means test not done, it should not become missing
    assert cleaned["A1Cresult"].notna().all()
