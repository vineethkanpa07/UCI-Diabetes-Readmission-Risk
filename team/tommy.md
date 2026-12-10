# Tommy Nordahl
Feature: risk prediction (training, `/predict` and the test-set results behind `/metrics`)

## Endpoints
- `POST /train` trains two models on the processed encounters and saves them to `models/risk_model.joblib`. It returns each model's test ROC AUC.
  - Returns 400 until `/upload` and `/encounters/process` have run.
  - Also returns 400 if `data/diabetes.db` was made by an older version of the app.
- `POST /predict` takes one patient's 9 values and returns:
  - `risk_score` (0–1)
  - `risk_level` (`low` / `medium` / `high`)
  - `top_factors`: up to 3 columns that raised this patient's risk the most, compared with a typical patient

  It rejects bad input with 422 (an unknown age range, negative counts, a missing column) and returns 400 if no model is trained or the saved one is out of date.

## Data and split
- The models learn from the processed data: one row per patient (first visit only), with patients who died or went to hospice removed. That's 69,990 patients, 9.0% readmitted within 30 days.
- **80/20 split**, stratified so both parts have about 9% readmitted, with `random_state=42` so it's the same every run.
  - 55,992 patients for training, 13,998 held out for testing.
  - Each patient appears once, so no patient is in both parts.

## Features (9)
- **8 number columns:**
  - age (`"[70-80)"` becomes 70)
  - days in hospital
  - lab tests
  - medications
  - outpatient, emergency and inpatient visits in the past year
  - number of diagnoses

  These are scaled with `StandardScaler`.
- **1 category column:** `discharge_disposition_id`, where the patient went after the hospital. It's one-hot encoded, because its values are labels, not amounts.
- Adding the discharge column raised ROC AUC from 0.606 to 0.646. In cross-validation on the training patients, adding diagnosis group, gender, race, A1C, insulin and other medications added at most 0.005, so I left them out to keep the model simple.

## Models
| Model | Test ROC AUC |
|---|---|
| Logistic regression (used by `/predict`) | 0.646 |
| Gradient boosting (`HistGradientBoostingClassifier`) | 0.642 |

- Both use `class_weight="balanced"`, because only 9% of patients are readmitted. Without it, a model can say "no" for everyone and be 91% accurate while being useless. That's also why we report ROC AUC, not accuracy.
- The two models tie. The limit is what these columns can tell us, not the type of model.
- Biggest drivers of risk (logistic regression weights):
  - **Where the patient went after the hospital:** going to a rehab facility, a psychiatric hospital or another inpatient facility instead of home raises risk the most.
  - **Hospital stays in the past year.**
- Because of class balancing, scores run high: the average is about 0.45, but only 9% of patients are readmitted. A score is a **ranking of risk, not a probability**.

## Risk levels
I picked the cutoffs by checking how often patients in each band were really readmitted, on the 13,998 test patients:

| Level | Score | Share of patients | Readmitted | vs. 9.0% average |
|---|---|---|---|---|
| low | below 0.40 | 29% | 5.2% | 0.6× |
| medium | 0.40 to 0.60 | 58% | 8.7% | 1.0× |
| high | 0.60 and up | 13% | 18.7% | 2.1× |

So "medium" means about average risk and "high" means about twice the average.

The trade-off:
- Flagging only "high" patients catches 27% of readmissions.
- Flagging everyone at 0.40 or above catches 83%, but flags 71% of patients.
- Vineeth's `/metrics/threshold` shows this for any cutoff.

## Explaining a prediction
`top_factors` uses a "what if" test: for each column, swap in a typical patient's value and rescore.
- If the score drops, that column raised this patient's risk, by the size of the drop.
- The typical patient (the median of each number column, and the most common age and discharge destination) comes from the training patients only.

Factors that move the score by less than 0.01 are left out as noise.

Example: a 70–80-year-old who had 2 hospital stays in the past year and went to a rehab facility scores 0.87 (high). `top_factors`:
1. Where the patient went after the hospital: rehab instead of home, +0.26
2. Hospital stays in the past year: 2 instead of 0, +0.11

## For teammates
- **Vineeth (`/metrics`):** `load_test_predictions(MODEL_PATH)` in `src/risk_model.py` gives one row per test patient (13,998) with `encounter_id`, `actual` (0/1) and a score column for each model in `MODEL_NAMES`.
- **Rohan (patient lookup):** the held-out patient IDs are saved in the model file as `test_encounter_ids`. `/predict` takes the same column names as the stored encounters, so a loaded patient can be sent straight to it.

## Files
- `src/risk_model.py`: features, training, saving/loading, risk levels and explanations
- `main.py`: the `/train` and `/predict` endpoints
- `src/models.py`: `TrainingReport`, `PatientFeatures`, `RiskPrediction`, `RiskFactor`
- `tests/test_model.py`: training, saving, `/predict`, input checks, risk levels and explanations

## Other work
- Rebuilt the MP3 data pipeline for this dataset: upload checks for the 50 columns, `?` read as missing, and processing steps that drop sparse columns, remove expired/hospice patients, keep first visits and add `readmitted_30`. Merged it as the main app.
- Took generated files out of git (`data/diabetes.db`, `__pycache__`, `.DS_Store`) and added `models/` to `.gitignore`.
