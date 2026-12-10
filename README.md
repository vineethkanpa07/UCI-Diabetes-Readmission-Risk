# Diabetes Readmission Risk

A Streamlit app, backed by a FastAPI server and SQLite, that estimates whether a diabetic patient will be readmitted to the hospital within 30 days.

In the app you can:
- look up a stored patient
- get their risk score and what raised it
- compare them with similar patients
- see how well the models work at different thresholds

DS3500 final project, **ML Model Integration** track.

> **Team, please check:** this README was drafted from the `team/` files and the code. Correct anything about your own feature, especially the PR numbers.

## How it works

```text
Streamlit (app.py)  --HTTP-->  FastAPI (main.py)  -->  SQLite (data/diabetes.db)
   ui/api_client.py                                -->  model file (models/risk_model.joblib)
```

- The Streamlit app never touches the database or the model directly. Every panel calls the API through `ui/api_client.py`.
- The API stores the encounters in SQLite. Lookup, cohort comparison and training all query that stored data.
- `/train` saves the trained models, plus the held-out test patients' scores, to a model file.

## Dataset

[Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI ML Repository).

- 101,766 hospital encounters of diabetic patients, 50 columns.
- The target is `readmitted` (`NO`, `>30` or `<30` days). We predict `<30`, stored as `readmitted_30` = 1 or 0.
- **No download needed.** The data is committed in `data/raw/`:
  - `diabetic_data.csv` is the encounters.
  - `IDS_mapping.csv` gives the names for the admission type, discharge disposition and admission source ids.
- Source paper: Strack et al. (2014), *Impact of HbA1c Measurement on Hospital Readmission Rates*.

### Cleaning (`POST /encounters/process`)

Each step can be switched off in the request body:

1. Drop mostly-empty columns: `weight` (~97% missing), `payer_code` (~40%) and `medical_specialty` (~49%).
2. Remove patients who died or went to hospice (`discharge_disposition_id` 11, 13, 14, 19, 20, 21), since they can't be readmitted.
3. Keep only each patient's first encounter, so no patient ends up in both the training and test sets.
4. Fill missing text with `"Unknown"`. The text value `"None"` in `A1Cresult`/`max_glu_serum` means "test not done" and is kept.
5. Add `readmitted_30`.

Result: 69,990 patients, 9.0% readmitted within 30 days.

## Setup and run

You need Python 3.11+.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Start the API in one terminal:

```bash
uvicorn main:app --reload         # API docs at http://127.0.0.1:8000/docs
```

Start the app in a second terminal:

```bash
streamlit run app.py              # opens http://localhost:8501
```

In the app's sidebar, click **Set up everything** (takes about 15 seconds). It uploads `data/raw/diabetic_data.csv`, cleans it and trains the models. You only need to do this once: `data/diabetes.db` and `models/` stay on disk. They're not in git, so everyone builds them locally this way.

To run the same setup without the app:

```bash
curl -F "file=@data/raw/diabetic_data.csv" http://127.0.0.1:8000/upload
curl -X POST http://127.0.0.1:8000/encounters/process
curl -X POST http://127.0.0.1:8000/train
```

If the API runs somewhere else, set `API_URL` before starting Streamlit, e.g. `API_URL=http://127.0.0.1:9000 streamlit run app.py`.

## Tests

```bash
pytest
```

The tests use `fixtures/sample_encounters.csv` (20 real rows) and temporary databases and model files. They don't need the API running or a trained model, and they don't touch your local `data/diabetes.db` or `models/`.

## Features and who built them

| Member | Feature | Endpoints | Tests | Branch |
|---|---|---|---|---|
| Rohan Ramdhani | Patient lookup + Streamlit app | `GET /encounters/{id}`, `GET /encounters/lookup` | `tests/test_lookup.py`, `tests/test_ui.py` | `feature/patient-lookup`, `feature/streamlit-ui` |
| Tommy Nordahl | Risk prediction | `POST /train`, `POST /predict` | `tests/test_model.py` | `feature/models`, `feature/predict-explanations` |
| Madhav Sabu | Similar-patients comparison | `GET /cohort` | `tests/test_cohort.py` | `madhavsabu` |
| Vineeth Kanpa | Threshold and model performance | `GET /metrics`, `GET /metrics/threshold`, `GET /metrics/range` | `tests/test_metrics.py` | `feature/metrics`, `feature/metrics-range`, `feature/metrics-plots` |

Each section below lists the member's own work. More detail is in `team/<name>.md`.

### Patient lookup (Rohan)
- `GET /encounters/{id}` returns one stored encounter.
  - Id columns get readable names from `IDS_mapping.csv` (e.g. admission type 1 = "Emergency").
  - `in_test_set` says whether `/train` held this patient out for testing.
  - Returns 400 for an id of 0 or below, 422 for a non-number and 404 for an unknown id.
- `GET /encounters/lookup` returns a short list of matching patients plus `total_matches`.
  - Optional filters: `age`, `gender`, `admission_type_id`, `prior_inpatient`, `readmitted`. They take the same values as `/cohort`, and a typo returns 422.
  - `test_set_only=true` lists only patients the model never trained on, so their risk score is a fair test.
- **Streamlit app** (`app.py`, `ui/`):
  - Three tabs, plus a setup sidebar.
  - Loading a patient fills in the prediction form, the similar-patients filters and the "would this patient be flagged" check.
  - API errors are shown as readable messages.

### Risk prediction (Tommy)
- `POST /train` trains logistic regression and gradient boosting on an 80/20 stratified split. Both use `class_weight="balanced"`, because only 9% of patients are readmitted.
- `POST /predict` returns `risk_score` (0–1) and `risk_level`:
  - low: below 0.40
  - medium: 0.40 to under 0.60
  - high: 0.60 and above
  - With the explanation update, it also returns `top_factors`: the values that raised this patient's score most compared with a typical patient.
- Uses 9 features: age, days in hospital, lab tests, medications, outpatient/emergency/inpatient visits in the past year, number of diagnoses, and discharge disposition.

### Similar-patients comparison (Madhav)
- `GET /cohort` returns the cohort size, the cohort's 30-day readmission rate and the overall rate.
  - Filters: age, admission type, prior inpatient stays (0 / 1 / 2+), gender.
  - Cohorts under 30 patients are flagged with `small_cohort`.
- Also has a standalone HTML page at `/static/cohort.html`.

### Threshold and model performance (Vineeth)
- `GET /metrics` returns, for both models, on the held-out test patients:
  - ROC AUC and PR AUC
  - ROC and PR curve points
  - calibration bins
- `GET /metrics/threshold?t=` counts flagged patients, caught readmissions, missed readmissions and false alarms at threshold `t`. `t` must be between 0 and 1.
- `GET /metrics/range?low=&high=` counts patients and readmissions in a score band.
- Also has a standalone HTML page at `/static/metrics.html`.

## Caching

Caching is optional on the ML track. We use it for `/cohort`.

- **What's cached:** each `/cohort` response, in fakeredis.
- **Key:** built from the filters sorted by name, so the same filters in any order hit the same entry (e.g. `cohort:age=[70-80)&gender=Female`).
- **Expiry:** each entry has a 1-hour TTL.
- **Invalidation:** the whole cache is cleared whenever `/upload` or `/encounters/process` changes the data.
- The response's `cache_hit` field says whether the answer came from the cache.
- `/encounters` (the MP3 listing) is also cached, for 90 seconds.

## Results and limitations

| Model | Test ROC AUC | Test PR AUC |
|---|---|---|
| Logistic regression (used by `/predict`) | 0.646 | 0.172 |
| Gradient boosting | 0.642 | 0.173 |

On 13,998 held-out test patients; random guessing gets ROC AUC 0.5 and PR AUC 0.09.

- **Modest accuracy:** the models rank patients better than chance, but not by much. Readmission depends on things this dataset doesn't record, like care after discharge.
- **Scores aren't probabilities:** `class_weight="balanced"` makes scores run high. See the calibration chart. Read a score as a ranking, not a percent chance.
- **The threshold is a trade-off:** at 0.5, logistic regression catches 660 of 1,257 readmissions but also flags 3,928 patients who weren't readmitted.
- **Old data:** the data covers 1999–2008 from US hospitals, so it may not reflect care today.

## Project structure

```text
├── app.py                  # Streamlit app (run with: streamlit run app.py)
├── ui/
│   ├── api_client.py       # the HTTP client every panel uses
│   └── helpers.py          # turns a patient into /predict and /cohort inputs
├── main.py                 # FastAPI app and all endpoints
├── src/
│   ├── storage.py          # SQLite queries (lookup, cohort, ...)
│   ├── database.py         # connection helper
│   ├── cache.py            # fakeredis cache for /encounters and /cohort
│   ├── risk_model.py       # training, saving, predicting
│   ├── metrics.py          # numbers behind /metrics
│   ├── labels.py           # readable names from IDS_mapping.csv
│   ├── models.py           # pydantic request/response models
│   ├── middleware.py       # request logging
│   └── utils.py            # logging setup
├── data_pipeline/          # validation and cleaning (from MP1–3)
├── data/raw/               # the UCI dataset (committed)
├── static/                 # standalone HTML pages for /cohort and /metrics
├── fixtures/               # 20-row sample for tests
├── tests/
└── team/                   # each member's feature notes
```
