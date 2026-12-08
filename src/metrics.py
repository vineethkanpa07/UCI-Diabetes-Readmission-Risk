"""Numbers for /metrics and /metrics/threshold.

Everything here uses the table from load_test_predictions(): one row per test
patient (patients the models never trained on), with "actual" (1 = readmitted
within 30 days) and one score column per model.
"""
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, roc_auc_score

from .risk_model import MODEL_NAMES

# The thresholds we draw the ROC and PR curves at: 0.00, 0.05, ..., 1.00
CURVE_THRESHOLDS = [round(i * 0.05, 2) for i in range(21)]


def threshold_counts(table, name, t):
    """How one model does if every patient with a score >= t gets flagged."""
    flagged = table[name] >= t
    readmitted = table["actual"] == 1

    caught = int((flagged & readmitted).sum())        # flagged and really readmitted
    missed = int((~flagged & readmitted).sum())       # readmitted but not flagged
    false_alarms = int((flagged & ~readmitted).sum())  # flagged but not readmitted

    return {
        "flagged": int(flagged.sum()),
        "caught": caught,
        "missed": missed,
        "false_alarms": false_alarms,
    }


def range_counts(table, name, low, high):
    """How many test patients have a score in [low, high), and how many of them
    were really readmitted.

    low is included and high is not, so bands like 0-0.4, 0.4-0.6 and 0.6-1
    never overlap. The one exception: when high is 1, a score of exactly 1 is
    included, so the top band still covers every score.
    """
    if high >= 1:
        in_range = table[name] >= low
    else:
        in_range = (table[name] >= low) & (table[name] < high)

    patients = int(in_range.sum())
    readmitted = int((in_range & (table["actual"] == 1)).sum())

    return {
        "patients": patients,
        "readmitted": readmitted,
        # share of the patients in this range who were really readmitted
        # (None when no patients fall in the range)
        "readmission_rate": round(readmitted / patients, 4) if patients else None,
    }


def curve_points(table, name):
    """Points for the ROC and PR curves, one per threshold in CURVE_THRESHOLDS.

    ROC curve: x = false positive rate, y = true positive rate (recall)
    PR curve:  x = recall, y = precision
    """
    total_readmitted = int((table["actual"] == 1).sum())
    total_not_readmitted = len(table) - total_readmitted

    roc = []
    pr = []
    for t in CURVE_THRESHOLDS:
        counts = threshold_counts(table, name, t)
        recall = counts["caught"] / total_readmitted if total_readmitted else 0
        false_positive_rate = counts["false_alarms"] / total_not_readmitted if total_not_readmitted else 0
        # nobody flagged means no precision to measure, so skip that point
        if counts["flagged"] > 0:
            precision = counts["caught"] / counts["flagged"]
            pr.append({"threshold": t, "recall": round(recall, 4), "precision": round(precision, 4)})
        roc.append({
            "threshold": t,
            "false_positive_rate": round(false_positive_rate, 4),
            "true_positive_rate": round(recall, 4),
        })
    return roc, pr


def calibration_bins(table, name, n_bins=10):
    """Split scores into 10 bins (0-0.1, 0.1-0.2, ...) and compare the average
    score in each bin with how many of those patients were really readmitted.
    A perfectly calibrated model has the two numbers equal. Empty bins are left out.
    """
    actual_rate, average_score = calibration_curve(table["actual"], table[name], n_bins=n_bins)
    return [
        {"average_score": round(float(s), 4), "actual_rate": round(float(a), 4)}
        for s, a in zip(average_score, actual_rate)
    ]


def model_metrics(table):
    """Everything /metrics returns, for every model."""
    results = {}
    for name in MODEL_NAMES:
        roc, pr = curve_points(table, name)
        results[name] = {
            # ROC AUC: chance a readmitted patient scores higher than a
            # non-readmitted one (0.5 = random guessing, 1 = perfect)
            "roc_auc": round(float(roc_auc_score(table["actual"], table[name])), 4),
            # PR AUC (average precision): compare it to readmission_rate,
            # which is what random guessing would get
            "pr_auc": round(float(average_precision_score(table["actual"], table[name])), 4),
            "roc_curve": roc,
            "pr_curve": pr,
            "calibration": calibration_bins(table, name),
        }
    return results
