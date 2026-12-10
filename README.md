# Diabetes Readmission Risk

This project predicts how likely a diabetic patient is to be readmitted to the hospital within 30 days. It uses the [UCI Diabetes 130-US Hospitals dataset](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008).

It has two parts:

- **API** ([main.py](main.py)): a FastAPI server that stores the data, cleans it, trains the models and returns predictions.
- **UI** ([app.py](app.py)): a Streamlit app where you look up patients, see their risk, compare them with similar patients and check how well the models perform. The UI gets all its data from the API, so **the API must be running before you start the UI**.

---

## What this project is for

### The problem

When a patient is readmitted soon after leaving the hospital, it often means their discharge plan didn't work, whether because of missed follow-ups, medication problems or a condition that wasn't under control. Readmissions are hard on patients and expensive for hospitals. Diabetic patients are readmitted often, so it helps to know before discharge which of them need extra support.

### What it does

The app answers three questions about a patient:

1. **How likely are they to be readmitted within 30 days?** The app gives a risk score and a level (low, medium or high). It also lists the factors that raised the score most, such as several hospital stays in the past year or being discharged to a rehab facility instead of home.
2. **How do patients like them usually do?** It shows the real 30-day readmission rate of similar patients (same age group, admission type, past hospital stays and gender) next to the rate for everyone.
3. **How far can the model be trusted?** It shows how well the models do on patients they never trained on, and how many readmissions a given risk cutoff would catch or miss.

### Who it's for

- **Care coordinators and discharge planners**, who decide which patients get extra follow-up, such as a phone call after discharge, a medication review or an early clinic appointment. The risk level helps them rank patients, and the top factors show why a patient was flagged.
- **Hospital quality and data analysts**, who want to see what drives readmissions and how a flagging rule would work: for example, how many patients they would need to follow up with to catch most readmissions.
- **Students and data science learners**, who want an end-to-end example covering data cleaning, model training, a REST API and an interactive UI built on a real healthcare dataset.

### Example uses

- **Ranking patients before discharge:** look up a patient, check their risk level, and give high-risk patients a follow-up plan.
- **Choosing a flagging cutoff:** on the Model performance tab, compare cutoffs. Flagging only "high" patients catches about 27% of readmissions, while flagging every patient scoring 0.40 or more catches about 83% but flags most patients.
- **Explaining a score:** change one value in the risk form (for example, where the patient went after discharge) and see how much the score moves.

### Limitations

- **This is a course project, not a clinical tool.** Don't use it to make real care decisions.
- The models are only somewhat better than chance: ROC AUC is about 0.65 on held-out patients. They are useful for ranking patients, not for predicting individuals with confidence.
- A score is a **ranking, not a probability**. The models were trained to weight the rare readmitted patients more heavily, so scores run high: the average score is about 0.45, but only about 9% of patients are readmitted.
- The data covers 130 US hospitals from 1999 to 2008, so it may not reflect current patients or care practices.

---

## Quick start

From the project folder:

```bash
# 1. Install (first time only)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Terminal 1: start the API
uvicorn main:app --reload

# 3. Terminal 2: start the UI (activate the environment again first)
source .venv/bin/activate
streamlit run app.py
```

Then, **in the UI sidebar, click "Set up everything"** (you only need to do this once). Each step is explained below.

---

## Requirements

- Python 3.11 or newer (developed on 3.13)
- No database server or Redis server is needed. The data is stored in a local SQLite file, and the cache runs in memory.

The dataset comes with the repo, in [data/raw/](data/raw/):

| File | What it is |
|---|---|
| `diabetic_data.csv` | The patient encounters |
| `IDS_mapping.csv` | Readable names for the id columns (for example, admission type 1 = Emergency) |

---

## Step 1: Install

Do this once. Run it from the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Windows:** activate with `.venv\Scripts\activate` instead of `source .venv/bin/activate`.

Each time you open a new terminal for this project, activate the environment again with `source .venv/bin/activate`.

---

## Step 2: Start the API

In your **first terminal**:

```bash
uvicorn main:app --reload
```

The API runs at **http://127.0.0.1:8000**. Keep this terminal open.

To check it's working, open http://127.0.0.1:8000/health. It should show `{"status": "ok", ...}`.

---

## Step 3: Start the UI

Open a **second terminal**, go to the project folder and run:

```bash
source .venv/bin/activate
streamlit run app.py
```

Your browser should open **http://localhost:8501** by itself. If it doesn't, open that address yourself.

If the sidebar says the API isn't connected, go back to Step 2 and make sure the API terminal is still running.

---

## Step 4: Load the data and train the models (first run only)

A fresh copy of the project has no database and no trained model. Neither one is saved in git. In the UI sidebar:

1. Click **Set up everything**.
2. Wait for the green "Train: done" message. Training can take a little while.

That button runs three steps in order. You can also run them one at a time under **Or one step at a time**:

| Step | What it does | Creates |
|---|---|---|
| 1. Upload data | Loads `data/raw/diabetic_data.csv` into the database | `data/diabetes.db` |
| 2. Process (clean) | Checks and cleans the data, keeping one row per patient | updates `data/diabetes.db` |
| 3. Train models | Trains a logistic regression model and a gradient boosting model | `models/risk_model.joblib` |

Both files are kept, so the next time you start the app you can skip this step. Run it again if you change the data, or if the app says the saved model or data is out of date.

To use a different CSV, choose it with **Other CSV (optional)** before you click the button. It must have the same 50 columns as `diabetic_data.csv`.

---

## Using the UI

The app has three tabs:

| Tab | What you can do |
|---|---|
| **1. Find a patient** | Search patients by age, gender, admission type, past hospital stays or outcome, or load one by encounter ID |
| **2. Risk and similar patients** | See a patient's risk score (low, medium or high) and the factors that raised it the most, and compare their group's readmission rate with the overall rate |
| **3. Model performance** | Compare both models with ROC curves, precision-recall curves and calibration, and see how many patients are flagged at different cutoffs |

When you load a patient in tab 1, their values are filled in on tab 2 for you.

---

## Running the tests

With the environment activated, from the project folder:

```bash
pytest
```

The tests do not need the API or UI to be running. They use their own temporary data.

---

## Other ways to use the API

While the API is running, you can also open:

| Address | What it is |
|---|---|
| http://127.0.0.1:8000/docs | Interactive docs where you can try every endpoint |
| http://127.0.0.1:8000/static/metrics.html | Model performance page (plain HTML) |
| http://127.0.0.1:8000/static/cohort.html | Similar-patients page (plain HTML) |

### Main endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Check the API is running |
| POST | `/upload` | Upload an encounters CSV |
| POST | `/encounters/process` | Clean the uploaded data |
| POST | `/train` | Train and save the models |
| POST | `/predict` | Risk score for one patient |
| GET | `/encounters/lookup` | Find patients by filters |
| GET | `/encounters/{encounter_id}` | Get one patient |
| GET | `/cohort` | Readmission rate of similar patients |
| GET | `/metrics` | Model performance on the held-out test patients |
| GET | `/metrics/threshold` | Patients flagged at a given cutoff |
| GET | `/metrics/range` | Patients scored within a range |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| UI says "The app needs the API running" | Start the API (Step 2) in another terminal |
| "No processed encounters" or "No trained model" | Click **Set up everything** in the sidebar (Step 4) |
| "The saved model is out of date" or "stored data is from an older version" | Click **Set up everything** again |
| `command not found: uvicorn` or `streamlit` | Activate the environment: `source .venv/bin/activate` |
| Port 8000 is already in use | Start the API on another port, then tell the UI where it is: `uvicorn main:app --reload --port 8001`, then `API_URL=http://127.0.0.1:8001 streamlit run app.py` |

---

## Project layout

```
main.py            FastAPI app (all endpoints)
app.py             Streamlit UI
ui/                API client and helpers used by the UI
src/               Storage, caching, data models, risk model, metrics
data_pipeline/     Loading, checking and cleaning the data
static/            Plain HTML pages served by the API
data/raw/          The dataset
tests/             pytest tests
team/              What each team member built
```
