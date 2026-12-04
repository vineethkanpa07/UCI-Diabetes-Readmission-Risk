I rebuilt the MP3 movie API in place inside mp3-movie-api/, starting from your local main and keeping MP3's structure. It now loads, stores and cleans diabetic_data.csv. All 11 tests pass, and I ran it on the full 101,766-row file. Nothing is committed yet, and the setup/foundation branch isn't used anywhere.

What changed from MP3:

main.py: the endpoints are now /health, /upload, /encounters, /encounters/search and /encounters/process, in place of the movie ones. Request logging is switched on; MP3 defined it but never turned it on.
Upload: it requires the dataset's 50 columns and reads ? as missing. The text value "None" is kept, because in A1Cresult and max_glu_serum it means "test not done". Column names with hyphens become underscores (glyburide-metformin → glyburide_metformin) so they work in SQL.
src/storage.py: the table's columns now follow the data, since processing removes some columns and adds readmitted_30. Search only accepts column names that exist in the table.
data_processor.py: MP3's rule of deleting every row with a missing value would remove nearly all rows here, because weight is 97% missing. Processing now runs these steps, each of which can be switched off in the request settings:
Drop the mostly empty columns (weight, payer_code, medical_specialty).
Remove patients who died or went to hospice.
Keep only each patient's first visit.
Fill missing text with "Unknown".
Add readmitted_30.
Validation: rows with a readmitted value other than NO, >30 or <30 are now removed.
Results on the real data: upload takes 0.6 s. Processing takes 2.8 s and cuts 101,766 rows down to 69,990, one per patient, with an 8.98% 30-day readmission rate.

Problems fixed along the way:

Diagnosis codes became numbers in small files. With no letter codes present, pandas turned 427 into 427.0, and those blanks weren't filled. The codes are now always read as text, and a test covers it.
The original code didn't start in this environment. It imported the yaml package, which isn't installed. That import now only happens when a YAML file is actually loaded.
remove_outliers crashed on a missing column. Its skip check ran in a separate loop from the actual work; the two loops are now one.
Other file changes:

requirements.txt was a full copy of your conda environment that wouldn't install on anyone else's machine. It's now an 8-package list matching the versions in your environment.
The movie fixture is replaced by fixtures/sample_encounters.csv: 20 real rows chosen so that every cleaning step has something to do.
To run it locally:


cd mp3-movie-api
uvicorn main:app --reload
curl -F "file=@../data/raw/diabetic_data.csv" localhost:8000/upload
curl -X POST localhost:8000/encounters/process