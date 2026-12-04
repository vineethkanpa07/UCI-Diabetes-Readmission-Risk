# UCI-Diabetes-Readmission-Risk

A FastAPI app that estimates whether a diabetic patient will be readmitted to the hospital within 30 days, and compares a patient to similar patients. It builds on the structure from MP3 (SQLite storage, caching, a data pipeline and tests).

> **Status: first draft.** The structure and basic endpoints work, but the model, cutoffs and features still need real work. See the plan below.

## Dataset

[Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI ML Repository)

- ~101,766 hospital encounters for diabetic patients, 50 columns
- Target: `readmitted`, one of `NO`, `>30` or `<30` days. We predict **`<30`** (stored as `readmitted_30` = 1/0).
- Missing values are written as `?`. `weight` is ~97% missing and `payer_code` ~40%, so both are dropped.
- The data is committed in `data/raw/` (`diabetic_data.csv` and `IDS_mapping.csv`), so there is nothing to download.
- `IDS_mapping.csv` explains what the `admission_type_id`, `discharge_disposition_id` and `admission_source_id` numbers mean.

Paper the dataset comes from: Strack et al. (2014), *Impact of HbA1c Measurement on Hospital Readmission Rates*.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python scripts/train_model.py     # cleans data, loads data/diabetes.db, trains models/risk_model.joblib
uvicorn main:app --reload         # API docs at http://127.0.0.1:8000/docs
pytest
```

`data/diabetes.db` and `models/` are in `.gitignore`. Everyone builds them locally with `train_model.py` (takes a few seconds).

## Project structure

```text
├── main.py                  # FastAPI app and endpoints
├── src/
│   ├── storage.py           # SQLite: save encounters, lookups, cohort query
│   ├── database.py          # sqlite connection helper
│   ├── cache.py             # cohort cache (fakeredis)
│   ├── risk_model.py        # train / load / predict
│   ├── models.py            # pydantic request/response models
│   ├── middleware.py        # request logging (from MP3)
│   └── utils.py             # logging setup
├── data_pipeline/
│   └── cleaning.py          # load csv, check columns, clean, diagnosis groups
├── data/raw/                # the UCI dataset
├── reports/                 # readable model output (from train_model.py)
├── scripts/
│   ├── train_model.py       # clean -> SQLite -> train -> export (run this first)
│   └── export_model.py      # writes reports/ from the trained model
├── fixtures/sample_encounters.csv   # FAKE 60-row sample for tests only
├── tests/
└── team/                    # each person's planned feature
```

## Data cleaning (draft)

1. Treat `?` as missing. Keep the value `None` in `A1Cresult`/`max_glu_serum` because it means "test not done".
2. Drop `weight` and `payer_code`.
3. Remove encounters where the patient died or went to hospice (`discharge_disposition_id` 11, 13, 14, 19, 20, 21), since they can't be readmitted.
4. Remove `Unknown/Invalid` gender.
5. Keep only the **first encounter per patient** (`patient_nbr`), so the same person can't be in both train and test.
6. Add `age_group` (`[70-80)` becomes `70-80`), `diag_1_group` (ICD-9 code grouped into Circulatory, Respiratory, Diabetes and so on) and `readmitted_30`.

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
| GET | `/metrics` | ROC-AUC, PR-AUC, curve points and calibration bins for both models | Vineeth |
| GET | `/metrics/threshold?t=0.3` | flagged patients, caught readmissions and missed readmissions at threshold `t` (0–1) | Vineeth |

## Model (draft)

- Baseline: logistic regression with one-hot encoded categoricals and scaled numeric features, `class_weight="balanced"` (only ~9% of patients are readmitted within 30 days).
- First run on the real data: cleaning keeps **69,987** of 101,766 encounters, 30-day readmission rate **9.0%**, baseline test **ROC AUC 0.648**.
- Evaluated with ROC AUC on a stratified 80/20 split. Accuracy is misleading here because predicting "no" for everyone gets ~91%.
- `models/risk_model.joblib` is binary. `train_model.py` also writes readable copies to `reports/`: `model_coefficients.csv` (every feature's weight and odds ratio, most important first) and `model_summary.json` (scores and settings).
- Risk levels (`low` / `medium` / `high`) use placeholder cutoffs of 0.4 and 0.6.

## Plan / TODO

**Data**
- [ ] EDA notebook: readmission rate by age, admission type, prior visits and diagnosis group
- [ ] Use `IDS_mapping.csv` to show readable names instead of ID numbers
- [ ] Decide what to do with the medication columns (23 drugs) and `medical_specialty`

**Model (Tommy)**
- [ ] Compare against a tree model (random forest / gradient boosting)
- [ ] Report precision/recall, not just AUC, and pick risk cutoffs from that
- [ ] Explain the top features behind a prediction

**Cohort comparison (Madhav)**
- [ ] Add more filters if useful, and a minimum cohort size so tiny groups aren't shown
- [ ] Comparison chart in the UI

**Threshold and model performance (Vineeth)**
- [ ] `/metrics`: ROC-AUC, PR-AUC, ROC/PR curve points, calibration bins for both models
- [ ] `/metrics/threshold?t=`: flagged / caught / missed counts, return 400 if `t` is outside 0–1
- [ ] UI: threshold slider, "would this patient be flagged" indicator, ROC/PR curves

**App**
- [ ] Simple UI: look up a patient, show risk score + cohort comparison chart
- [ ] More tests (bad uploads, unknown encounter, predict without model)

## Team

- Vineeth Kanpa
- Madhav Sabu
- Tommy Nordahl
