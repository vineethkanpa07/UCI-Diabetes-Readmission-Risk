from typing import Optional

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
    roc_auc: float
    features: list[str]
