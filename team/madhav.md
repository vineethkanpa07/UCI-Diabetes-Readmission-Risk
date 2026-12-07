# Madhav
Feature: Similar-patients comparison
- GET /cohort?age=...&admission_type_id=...&prior_inpatient=...&gender=... returns the cohort size, the cohort's 30-day readmission rate, and the overall rate. All filters are optional: age like "[70-80)", admission_type_id 1-8, prior_inpatient "0", "1" or "2+", gender "Female" or "Male".
- An empty cohort returns a null rate. Cohorts under 30 encounters are flagged with small_cohort: true. Returns 400 until /upload and /encounters/process have run.
- Caching: the cache key is built from the sorted filters with a 1-hour TTL. /upload and /encounters/process clear it. The response reports whether it was a cache hit.
- UI: /static/cohort.html shows a bar chart of similar patients vs. all patients, with the cohort size and a small-cohort warning. Other panels load a patient by calling showCohort(patient) with a stored encounter.
