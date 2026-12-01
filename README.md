# UCI-Diabetes-Readmission-Risk

A FastAPI app that estimates whether a diabetic patient will be readmitted to the hospital within 30 days, and compares a patient to similar patients. It builds on the structure from MP3 (SQLite storage, caching, a data pipeline and tests).

> **Status: first draft.** The structure and basic endpoints work, but the model, cutoffs and features still need real work. See the plan below.

## Dataset

[Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI ML Repository)

- ~101,766 hospital encounters for diabetic patients, 50 columns
- Target: `readmitted`, one of `NO`, `>30` or `<30` days. We predict **`<30`** (stored as `readmitted_30` = 1/0).
- Missing values are written as `?`. `weight` is ~97% missing and `payer_code` ~40%, so both are dropped.
- `IDS_mapping.csv` explains what the `admission_type_id`, `discharge_disposition_id` and `admission_source_id` numbers mean.

Paper the dataset comes from: Strack et al. (2014), *Impact of HbA1c Measurement on Hospital Readmission Rates*.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python scripts/download_data.py   # only if data/raw/ is missing (the CSVs are committed)
python scripts/build_db.py        # cleans data/raw/diabetic_data.csv into data/diabetes.db
python scripts/train_model.py     # trains models/risk_model.joblib from the database
uvicorn main:app --reload         # API docs at http://127.0.0.1:8000/docs
pytest
```

The raw CSVs in `data/raw/` are committed. The database (`*.db`) and `models/` are in `.gitignore`, so everyone builds them locally with the scripts above. Python 3.11+ is required (tested on 3.13).

## Project structure

```text
├── main.py                  # FastAPI app and endpoints
├── src/
│   ├── storage.py           # SQLite: save encounters, lookups, cohort queries
│   ├── database.py          # sqlite connection helper
│   ├── cache.py             # cohort cache (fakeredis)
│   ├── risk_model.py        # train / load / predict
│   ├── models.py            # pydantic request/response models
│   ├── middleware.py        # request logging (from MP3)
│   └── utils.py             # logging setup
├── data_pipeline/
│   ├── data_loaders.py      # read raw csv ("?" -> missing)
│   ├── data_validator.py    # required columns and target values
│   └── data_processor.py    # cleaning and feature columns
├── scripts/
│   ├── download_data.py
│   ├── build_db.py
│   └── train_model.py
├── fixtures/sample_encounters.csv   # FAKE 60-row sample for tests only
├── tests/
├── team/                    # each person's planned feature
└── mp3-movie-api/           # MP3 code, kept for reference
```

## Data cleaning (draft)

1. Treat `?` as missing. Keep the value `None` in `A1Cresult`/`max_glu_serum` because it means "test not done".
2. Drop `weight` and `payer_code`.
3. Remove encounters where the patient died or went to hospice (`discharge_disposition_id` 11, 13, 14, 19, 20, 21), since they can't be readmitted.
4. Remove `Unknown/Invalid` gender.
5. Keep only the **first encounter per patient** (`patient_nbr`), so the same person can't be in both train and test.
6. Add `age_group` (`[70-80)` becomes `70-80`), `admission_type` (readable name from `IDS_mapping.csv`; codes 5, 6 and 8 become `Unknown`), `diag_1_group` (ICD-9 code grouped into Circulatory, Respiratory, Diabetes and so on) and `readmitted_30`.
7. Add `split` (`train`/`test`, 80/20, stratified on `readmitted_30`, seed 42). It is stored in the database so model training uses the `train` rows and model evaluation always uses the same `test` patients.

The validator also removes rows with non-numeric or negative values in numeric columns (from the MP1 validator). After cleaning: 69,987 patients, 8.98% readmitted within 30 days, 13,998 in the test split.

## API endpoints

| Method | Path | What it does | Owner |
|---|---|---|---|
| GET | `/health` | status check | |
| POST | `/upload` | upload `diabetic_data.csv`, clean it, replace stored data, clear cache | |
| GET | `/patients?limit=` | first N encounters + total count | |
| GET | `/patients/{encounter_id}` | one encounter | |
| GET | `/cohort?age_group=&admission_type=&prior_inpatient=&gender=&diag_group=` | cohort size, cohort 30-day readmission rate vs overall rate, cached, reports `cache_hit` | Madhav |
| POST | `/predict` | readmission probability + risk level for patient features | Tommy |
| GET | `/patients/{encounter_id}/risk` | risk for a stored encounter | Tommy |
| | TBD | | Vineeth |

## Model (draft)

- Baseline: logistic regression with one-hot encoded categoricals and scaled numeric features, `class_weight="balanced"` (only ~9% of patients are readmitted within 30 days).
- Evaluated with ROC AUC on the `test` split stored in the database (first baseline: 0.648). Accuracy is misleading here because predicting "no" for everyone gets ~91%.
- Risk levels (`low` / `medium` / `high`) use placeholder cutoffs of 0.4 and 0.6.

## Plan / TODO

**Data**
- [ ] EDA notebook: readmission rate by age, admission type, prior visits and diagnosis group
- [ ] Use `IDs_mapping.csv` to show readable names instead of ID numbers
- [ ] Decide what to do with the medication columns (23 drugs) and `medical_specialty`

**Model (Tommy)**
- [ ] Compare against a tree model (random forest / gradient boosting)
- [ ] Report precision/recall, not just AUC, and pick risk cutoffs from that
- [ ] Explain the top features behind a prediction

**Cohort comparison (Madhav)**
- [ ] Add more filters if useful, and a minimum cohort size so tiny groups aren't shown
- [ ] Comparison chart in the UI

**App**
- [ ] Simple UI: look up a patient, show risk score + cohort comparison chart
- [ ] More tests (bad uploads, unknown encounter, predict without model)
- [ ] Vineeth's feature: TBD

## Team

- Vineeth Kanpa
- Madhav Sabu
- Tommy Nordahl
