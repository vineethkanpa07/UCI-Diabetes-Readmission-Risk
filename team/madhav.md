# Madhav
Planned feature: Similar-patients comparison
- GET/cohort?age_group=...&admission_type=...&prior_inpatient=... returns the cohort size, the cohort's readmission rate, and the overall rate.
- Caching: the cache key is built from the sorted query parameters with a TTL (the data doesn't change at runtime). The response reports whether it was a cache hit.
- UI: a comparison chart next to the risk score using the loaded patient's attributes.