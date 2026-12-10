# Rohan Ramdhani
Feature: Patient lookup

My part lets you find a stored patient and load them into the rest of the app. GET /encounters/{encounter_id} returns one encounter, and it also turns the id columns into readable names using IDS_mapping.csv (so admission type 1 shows as "Emergency" instead of just 1). GET /encounters/lookup gives back a short list of patients to pick from plus how many matched in total. You can filter by age, gender, admission type, prior hospital stays (0, 1, 2+) and the real outcome, and they use the same values as /cohort so it lines up with the cohort part.

For validation, the id has to be a positive number (400 if not), a text id gives 422, and an id that isn't stored gives 404. Wrong filter values like gender=female also give 422. Both endpoints give 400 if nothing has been uploaded yet.

Each patient also has in_test_set, which says if /train held them out for testing. If you set test_set_only=true it only shows those patients, so when you get a risk score for them it's on someone the model never trained on.

Tests: tests/test_lookup.py

Feature: Streamlit app (app.py, ui/)

I also made the Streamlit app that puts everyone's features together. It has three tabs: find a patient (mine), risk score and similar patients (Tommy and Madhav), and model performance (Vineeth). The sidebar has a button that uploads the data, cleans it and trains the models so you can set it up in one click. When you load a patient in the first tab it fills in the prediction form, the similar patients filters and the "would this patient be flagged" check, so you don't have to type everything in again.

All the calls go through ui/api_client.py over HTTP. If the API sends an error (400/404/422) or isn't running, it shows a readable message instead of crashing.

Tests: tests/test_ui.py (the helper functions, the client against the real API, and the page itself using Streamlit's AppTest)
