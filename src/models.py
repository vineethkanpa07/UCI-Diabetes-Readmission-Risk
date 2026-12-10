from typing import Literal, Optional

from pydantic import BaseModel, Field

from .storage import NUMERIC_COLUMNS

# Columns processing needs: the ids it filters on and the readmission target.
REQUIRED_COLUMNS = ["encounter_id", "patient_nbr", "discharge_disposition_id", "readmitted"]

# Mostly-missing columns: weight ~97%, medical_specialty ~49%, payer_code ~40%.
# Dropping rows with any missing value would delete almost every row unless
# these go first.
SPARSE_COLUMNS = ["weight", "payer_code", "medical_specialty"]

# discharge_disposition_id values meaning the patient died (11, 19, 20, 21)
# or went to hospice (13, 14). They cannot be readmitted. See IDS_mapping.csv.
EXPIRED_OR_HOSPICE_IDS = [11, 13, 14, 19, 20, 21]


class HealthResponse(BaseModel):
    status: str
    version: str


class ValidationSettings(BaseModel):
    required_columns: list[str] = Field(default_factory=lambda: list(REQUIRED_COLUMNS))
    numeric_columns: list[str] = Field(default_factory=lambda: list(NUMERIC_COLUMNS))


class MissingSettings(BaseModel):
    enabled: bool = True
    axis: str = "rows"
    # if set, text columns are filled with this instead of dropping
    fill_value: Optional[str] = "Unknown"


class OutlierSettings(BaseModel):
    enabled: bool = False
    columns: list[str] = Field(default_factory=list)
    method: str = "iqr"
    threshold: float = 1.5


class ProcessingSettings(BaseModel):
    drop_columns: list[str] = Field(default_factory=lambda: list(SPARSE_COLUMNS))
    exclude_discharge_ids: list[int] = Field(default_factory=lambda: list(EXPIRED_OR_HOSPICE_IDS))
    first_encounter_only: bool = True
    remove_duplicates: bool = True
    missing: MissingSettings = Field(default_factory=MissingSettings)
    outliers: OutlierSettings = Field(default_factory=OutlierSettings)
    add_target: bool = True


class ProcessConfig(BaseModel):
    validation: ValidationSettings = Field(default_factory=ValidationSettings)
    processing: ProcessingSettings = Field(default_factory=ProcessingSettings)


class EncounterUploadInfo(BaseModel):
    filename: str
    rows: int
    columns: int
    column_names: list[str]


class EncounterDataResponse(BaseModel):
    data: list[dict]
    total_rows: int


class EncounterProcessingReport(BaseModel):
    validation_rows_removed: int
    cleaning_report: dict


class TrainingReport(BaseModel):
    rows_trained: int
    rows_tested: int
    readmission_rate: float
    roc_auc: dict[str, float]  # one score per model
    features: list[str]


# The age ranges used in diabetic_data.csv; Literal makes /docs show a dropdown
# and rejects anything else with a 422 error.
AgeGroup = Literal[
    "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
    "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)",
]


class PatientFeatures(BaseModel):
    """One patient's values for the model. The examples fill in /docs."""
    age: AgeGroup = Field(examples=["[70-80)"])
    time_in_hospital: int = Field(ge=1, examples=[5], description="Days in hospital")
    num_lab_procedures: int = Field(ge=0, examples=[45])
    num_medications: int = Field(ge=0, examples=[15])
    number_outpatient: int = Field(ge=0, examples=[0], description="Outpatient visits in the past year")
    number_emergency: int = Field(ge=0, examples=[0], description="Emergency visits in the past year")
    number_inpatient: int = Field(ge=0, examples=[2], description="Hospital stays in the past year")
    number_diagnoses: int = Field(ge=1, examples=[8])
    discharge_disposition_id: int = Field(
        ge=1, examples=[1], description="Where the patient went: 1 = home, 3 = nursing facility, ... (IDS_mapping.csv)"
    )


class RiskFactor(BaseModel):
    """One column that raised a patient's risk, compared with a typical patient."""
    feature: str  # column name, e.g. "number_inpatient"
    label: str  # plain English, e.g. "Hospital stays in the past year"
    value: int | str  # this patient's value
    typical_value: int | str  # a typical patient's value
    effect: float  # how much lower the score would be with the typical value


class RiskPrediction(BaseModel):
    risk_score: float
    risk_level: str
    top_factors: list[RiskFactor]  # up to 3, biggest effect first; can be empty


class ModelMetrics(BaseModel):
    roc_auc: float
    pr_auc: float
    roc_curve: list[dict]
    pr_curve: list[dict]
    calibration: list[dict]


class MetricsResponse(BaseModel):
    test_patients: int
    readmission_rate: float  # share of test patients really readmitted
    models: dict[str, ModelMetrics]  # one entry per model


class ThresholdCounts(BaseModel):
    flagged: int
    caught: int
    missed: int
    false_alarms: int


class ThresholdResponse(BaseModel):
    threshold: float
    test_patients: int
    readmitted: int  # test patients who were really readmitted
    models: dict[str, ThresholdCounts]



class RangeCounts(BaseModel):
    patients: int
    readmitted: int
    readmission_rate: Optional[float]  # None when no patients are in the range


class RangeResponse(BaseModel):
    low: float
    high: float
    test_patients: int
    models: dict[str, RangeCounts]

Gender = Literal["Female", "Male"]

PriorInpatient = Literal["0", "1", "2+"]

MIN_COHORT_SIZE = 30

# The values of the readmitted column in diabetic_data.csv.
Readmitted = Literal["NO", ">30", "<30"]


class LookupResponse(BaseModel):
    total_matches: int  # how many encounters matched, before the limit
    data: list[dict]  # the first `limit` of them


class CohortResponse(BaseModel):
    filters: dict
    cohort_size: int
    cohort_readmission_rate: Optional[float]
    overall_readmission_rate: Optional[float]
    small_cohort: bool
    cache_hit: bool
