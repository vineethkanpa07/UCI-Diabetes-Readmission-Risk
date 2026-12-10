# Diabetes Readmission Risk

This is our DS3500 final project (ML Model Integration track). It's a Streamlit app that talks to a FastAPI server, which stores the data in SQLite and uses a trained model to guess whether a diabetic patient will come back to the hospital within 30 days. In the app you can look up a stored patient, get their risk score, compare them with similar patients, and see how well the model does at different thresholds.

> Team: I wrote this from our team/ files and the code, so fix anything about your own part that's wrong (and add PR numbers).

## How it works

```text
Streamlit (app.py)  --HTTP-->  FastAPI (main.py)  -->  SQLite (data/diabetes.db)
   ui/api_client.py                                -->  model file (models/risk_model.joblib)
```

The Streamlit app never reads the database or the model itself, every panel calls the API through `ui/api_client.py`. The API saves the encounters in SQLite and lookup, cohort and training all query that. `/train` saves both models and the test patients' scores to `models/risk_model.joblib`.

## Dataset

We use the [Diabetes 130-US Hospitals 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) dataset from UCI. It has 101,766 hospital encounters with 50 columns. The target is `readmitted` (`NO`, `>30` or `<30`), and we predict `<30`, which gets saved as `readmitted_30` (1 or 0). You don't have to download anything since the data is already in `data/raw/`: `diabetic_data.csv` is the encounters and `IDS_mapping.csv` has the names for the admission type, discharge disposition and admission source ids.

`POST /encounters/process` cleans the data (every step can be turned off in the request body). It drops `weight`, `payer_code` and `medical_specialty` since they're mostly empty, removes patients who died or went to hospice (discharge ids 11, 13, 14, 19, 20, 21) since they can't be readmitted, keeps only each patient's first encounter so nobody ends up in both training and test, fills missing text with `"Unknown"`, and adds `readmitted_30`. After that there are 69,990 patients and 9.0% were readmitted within 30 days.

## Setup and run

You need Python 3.11+.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Start the API in one terminal:

```bash
uvicorn main:app --reload         # docs at http://127.0.0.1:8000/docs
```

Start the app in another terminal:

```bash
streamlit run app.py              # opens http://localhost:8501
```

Then click **Set up everything** in the sidebar (takes about 15 seconds). It uploads `data/raw/diabetic_data.csv`, cleans it and trains the models. You only have to do this once because `data/diabetes.db` and `models/` stay on your computer (they're not in git, so everyone makes them this way).

You can also do the setup without the app:

```bash
curl -F "file=@data/raw/diabetic_data.csv" http://127.0.0.1:8000/upload
curl -X POST http://127.0.0.1:8000/encounters/process
curl -X POST http://127.0.0.1:8000/train
```

If the API is running somewhere else, set `API_URL` before starting Streamlit, like `API_URL=http://127.0.0.1:9000 streamlit run app.py`.

## Tests

```bash
pytest
```

The tests use `fixtures/sample_encounters.csv` (20 real rows) with temporary databases and model files, so they don't need the API running or a trained model and they won't mess with your own `data/diabetes.db` or `models/`.

## Features and who built them

| Member | Feature | Endpoints | Tests | Branch |
|---|---|---|---|---|
| Rohan Ramdhani | Patient lookup + Streamlit app | `GET /encounters/{id}`, `GET /encounters/lookup` | `tests/test_lookup.py`, `tests/test_ui.py` | `feature/patient-lookup`, `feature/streamlit-ui` |
| Tommy Nordahl | Risk prediction | `POST /train`, `POST /predict` | `tests/test_model.py` | `feature/models`, `feature/predict-explanations` |
| Madhav Sabu | Similar-patients comparison | `GET /cohort` | `tests/test_cohort.py` | `madhavsabu` |
| Vineeth Kanpa | Threshold and model performance | `GET /metrics`, `GET /metrics/threshold`, `GET /metrics/range` | `tests/test_metrics.py` | `feature/metrics`, `feature/metrics-range`, `feature/metrics-plots` |

More detail for each person is in `team/<name>.md`.

**Patient lookup (Rohan):** `GET /encounters/{id}` returns one stored encounter with readable names for the id columns from `IDS_mapping.csv` (like admission type 1 = "Emergency"), plus `in_test_set` which says if `/train` held that patient out for testing. It gives 400 for an id of 0 or less, 422 for something that isn't a number, and 404 for an id that isn't stored. `GET /encounters/lookup` returns a short list of matching patients and `total_matches`. The filters (`age`, `gender`, `admission_type_id`, `prior_inpatient`, `readmitted`) are all optional and use the same values as `/cohort`, and `test_set_only=true` only shows patients the model never trained on. Rohan also made the Streamlit app (`app.py`, `ui/`), where loading a patient fills in the prediction form, the similar patients filters and the "would this patient be flagged" check.

**Risk prediction (Tommy):** `POST /train` trains logistic regression and gradient boosting on an 80/20 stratified split. Both use `class_weight="balanced"` because only 9% of patients get readmitted. `POST /predict` takes 9 values (age, days in hospital, lab tests, medications, outpatient/emergency/inpatient visits in the past year, number of diagnoses, discharge disposition) and returns a `risk_score` from 0 to 1 and a `risk_level`: low under 0.40, medium 0.40 to under 0.60, and high 0.60 and up. With the explanation update it also returns `top_factors`, the values that raised the score the most compared with a typical patient.

**Similar-patients comparison (Madhav):** `GET /cohort` returns how many patients match, their 30-day readmission rate and the overall rate. You can filter by age, admission type, prior inpatient stays (0 / 1 / 2+) and gender, and groups under 30 patients get flagged with `small_cohort`. There's also a standalone page at `/static/cohort.html`.

**Threshold and model performance (Vineeth):** `GET /metrics` returns ROC AUC, PR AUC, the ROC and PR curve points and calibration bins for both models on the test patients. `GET /metrics/threshold?t=` counts flagged patients, caught readmissions, missed readmissions and false alarms at threshold `t` (between 0 and 1), and `GET /metrics/range?low=&high=` counts patients and readmissions in a score range. There's also a standalone page at `/static/metrics.html`.

## Caching

Caching is optional for the ML track, but we use it for `/cohort`. Each `/cohort` response gets saved in fakeredis with a key made from the filters sorted by name, so the same filters in any order hit the same entry (like `cohort:age=[70-80)&gender=Female`). Entries expire after 1 hour, and the whole cache gets cleared whenever `/upload` or `/encounters/process` changes the data. The `cache_hit` field in the response says if it came from the cache. `/encounters` (from MP3) is also cached for 90 seconds.

## Results and limitations

| Model | Test ROC AUC | Test PR AUC |
|---|---|---|
| Logistic regression (used by `/predict`) | 0.646 | 0.172 |
| Gradient boosting | 0.642 | 0.173 |

These are on the 13,998 test patients. Random guessing would get 0.5 ROC AUC and 0.09 PR AUC.

The models are better than guessing but not by a lot, probably because readmission depends on stuff this dataset doesn't have, like the care a patient gets after they leave. The scores also aren't real probabilities, since `class_weight="balanced"` makes them run high (you can see this in the calibration chart), so it's better to read them as a ranking. Picking a threshold is a trade-off too: at 0.5, logistic regression catches 660 of the 1,257 readmissions but also flags 3,928 patients who weren't readmitted. And the data is from 1999–2008, so it might not match how hospitals work now.

## Project structure

```text
├── app.py                  # Streamlit app (streamlit run app.py)
├── ui/
│   ├── api_client.py       # the HTTP client every panel uses
│   └── helpers.py          # turns a patient into /predict and /cohort inputs
├── main.py                 # FastAPI app and all the endpoints
├── src/
│   ├── storage.py          # SQLite queries (lookup, cohort, ...)
│   ├── database.py         # connection helper
│   ├── cache.py            # fakeredis cache for /encounters and /cohort
│   ├── risk_model.py       # training, saving, predicting
│   ├── metrics.py          # the numbers behind /metrics
│   ├── labels.py           # readable names from IDS_mapping.csv
│   ├── models.py           # pydantic request/response models
│   ├── middleware.py       # request logging
│   └── utils.py            # logging setup
├── data_pipeline/          # validation and cleaning (from MP1–3)
├── data/raw/               # the UCI dataset
├── static/                 # standalone HTML pages for /cohort and /metrics
├── fixtures/               # 20 row sample for tests
├── tests/
└── team/                   # each person's feature notes
```
