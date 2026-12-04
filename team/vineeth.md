# Threshold and model performance
•    GET /metrics returns ROC-AUC, PR-AUC, curve points, and calibration bins for both models. GET /metrics/threshold?t=0.3 returns the counts of flagged patients, caught readmissions, and missed readmissions.
•    Validation: t must be between 0 and 1.
•    UI: a threshold slider, a "would this patient be flagged" indicator, and ROC/PR curves.
