# Diabetes Readmission Risk

This is our DS3500 final project for the ML track. It's a Streamlit app that calls a FastAPI server, which stores hospital data in SQLite and uses a trained model to predict if a diabetic patient will be readmitted within 30 days. In the app you can look up a patient, get their risk score, compare them to similar patients, and see how well the model does.

## Data

We used the [Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) dataset from UCI. It's already in `data/raw/` so you don't need to download it. `diabetic_data.csv` has the patients and `IDS_mapping.csv` has the names for the id columns.

## How to run

```bash
pip install -r requirements.txt
```

Start the API in one terminal:

```bash
uvicorn main:app --reload
```

Start the app in another terminal:

```bash
streamlit run app.py
```

Then click **Set up everything** in the sidebar. It uploads the data, cleans it and trains the model. You only need to do this once.

## Tests

```bash
pytest
```

## Caching

`/cohort` results are cached with fakeredis for 1 hour, and the cache gets cleared when new data is uploaded or processed.

## Features

Each person's feature and tests are in `team/`.
