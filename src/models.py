from typing import Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    version: str


class UploadInfo(BaseModel):
    filename: str
    cleaning_report: dict


class CohortResponse(BaseModel):
    filters: dict
    cohort_size: int
    cohort_readmission_rate: float
    overall_readmission_rate: float
    cache_hit: bool


class PatientFeatures(BaseModel):
    time_in_hospital: int
    num_lab_procedures: int
    num_procedures: int
    num_medications: int
    number_outpatient: int
    number_emergency: int
    number_inpatient: int
    number_diagnoses: int
    age_group: str
    gender: str
    race: str = "Unknown"
    admission_type_id: int
    discharge_disposition_id: int
    admission_source_id: int
    diag_1_group: str
    A1Cresult: str = "None"
    insulin: str = "No"
    change: str = "No"
    diabetesMed: str = "Yes"


class RiskResponse(BaseModel):
    readmission_probability: float
    risk_level: str
    encounter_id: Optional[int] = None
