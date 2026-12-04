from typing import Literal, Optional

from pydantic import BaseModel, Field

# allowed values, so the /docs page shows dropdowns and typos get an error
AgeGroup = Literal["0-10", "10-20", "20-30", "30-40", "40-50", "50-60",
                   "60-70", "70-80", "80-90", "90-100"]
Gender = Literal["Female", "Male"]
Race = Literal["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Unknown"]
DiagGroup = Literal["Circulatory", "Respiratory", "Diabetes", "Digestive", "Injury",
                    "Musculoskeletal", "Genitourinary", "Neoplasms", "Other", "Missing"]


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
    # counts for this visit, or for the year before it
    time_in_hospital: int = Field(ge=1, le=14, description="days in hospital")
    num_lab_procedures: int = Field(ge=0)
    num_procedures: int = Field(ge=0)
    num_medications: int = Field(ge=0)
    number_outpatient: int = Field(ge=0, description="outpatient visits in the past year")
    number_emergency: int = Field(ge=0, description="ER visits in the past year")
    number_inpatient: int = Field(ge=0, description="hospital stays in the past year")
    number_diagnoses: int = Field(ge=1)

    age_group: AgeGroup
    gender: Gender
    race: Race = "Unknown"
    admission_type_id: int = Field(description="1 Emergency, 2 Urgent, 3 Elective (see IDS_mapping.csv)")
    discharge_disposition_id: int = Field(description="1 = discharged home (see IDS_mapping.csv)")
    admission_source_id: int = Field(description="7 = emergency room (see IDS_mapping.csv)")
    diag_1_group: DiagGroup
    A1Cresult: Literal["None", "Norm", ">7", ">8"] = "None"
    insulin: Literal["No", "Steady", "Up", "Down"] = "No"
    change: Literal["No", "Ch"] = "No"
    diabetesMed: Literal["Yes", "No"] = "Yes"


class RiskResponse(BaseModel):
    readmission_probability: float
    risk_level: str
    encounter_id: Optional[int] = None
