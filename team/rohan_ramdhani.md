# Rohan Ramdhani
Feature: Patient lookup
- GET /encounters/{encounter_id} returns one stored encounter, with readable names for admission type, discharge disposition and admission source (e.g. 1 -> "Emergency", from IDS_mapping.csv).
- GET /encounters/lookup?age=...&gender=...&admission_type_id=...&prior_inpatient=...&readmitted=...&limit=... returns a short list of matching patients to pick from, plus how many matched in total. All filters are optional and use the same values as /cohort.
- Validation: the ID must be a positive integer (400), text IDs return 422, and an unknown ID returns 404. Filter values are checked against the allowed values, so a typo like gender=female returns 422. Both endpoints return 400 until /upload has run.
- Held-out patients: every patient has in_test_set, saying whether /train held them out for testing. test_set_only=true only lists those patients, so a risk score for a looked-up patient is on data the model never trained on.
- Tests: tests/test_lookup.py
- TODO: UI search/select box that loads a patient, shows their details and real outcome, and fills the prediction form and cohort panel.
