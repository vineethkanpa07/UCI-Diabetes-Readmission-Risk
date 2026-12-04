# Rohan Ramdhani
Planned feature: Patient lookup
- GET /encounters/{id} returns one stored encounter. GET /encounters?age_group=...&admission_type=...&diag_group=...&limit=... returns a short, filtered list to pick from.
- Validation: the ID must be a positive integer and an unknown ID returns 404. Filter values are checked against the allowed values, so a typo returns 422.
- Readable labels: admission type, discharge disposition and admission source are shown by name (e.g. "Emergency") using IDS_mapping.csv, not as ID numbers.
- Held-out patients: lookup defaults to encounters from the model's test split, so the risk score for a loaded patient isn't on data the model was trained on.
- UI: a search/select box that loads a patient, shows their details and actual outcome, and fills the prediction form. The loaded patient is shared with the cohort and threshold panels.
