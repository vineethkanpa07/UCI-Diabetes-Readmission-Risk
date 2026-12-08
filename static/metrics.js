(function () {
  // Display names and colors for the two models
  const MODELS = {
    logistic_regression: { label: "Logistic regression", color: "#2563eb" },
    gradient_boosting: { label: "Gradient boosting", color: "#f97316" },
  };

  const message = document.getElementById("metrics-message");
  const summary = document.getElementById("metrics-summary");
  const slider = document.getElementById("threshold-slider");
  const sliderValue = document.getElementById("threshold-value");
  const rows = document.getElementById("threshold-rows");
  const patientScore = document.getElementById("patient-score");
  const patientFlag = document.getElementById("patient-flag");

  function showMessage(text, kind) {
    message.textContent = text;
    message.className = `metrics-message metrics-message-${kind}`;
    message.hidden = false;
  }

  async function getJson(url) {
    const response = await fetch(url);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      // 400 means a step was skipped; the API says which one
      throw new Error(body.detail || `The request to ${url} failed (status ${response.status}).`);
    }
    return body;
  }

  // One line chart with a line per model, plus an optional dashed reference line
  function lineChart(canvasId, datasets, xTitle, yTitle) {
    new Chart(document.getElementById(canvasId), {
      type: "scatter",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { min: 0, max: 1, title: { display: true, text: xTitle } },
          y: { min: 0, max: 1, title: { display: true, text: yTitle } },
        },
      },
    });
  }

  function modelLine(name, points) {
    return {
      label: MODELS[name].label,
      data: points,
      showLine: true,
      borderColor: MODELS[name].color,
      backgroundColor: MODELS[name].color,
      pointRadius: 2,
    };
  }

  function referenceLine(label, points) {
    return {
      label,
      data: points,
      showLine: true,
      borderColor: "#94a3b8",
      borderDash: [6, 6],
      pointRadius: 0,
    };
  }

  function drawCharts(metrics) {
    const names = Object.keys(metrics.models);

    lineChart("roc-chart", [
      ...names.map((name) => modelLine(name, metrics.models[name].roc_curve.map(
        (p) => ({ x: p.false_positive_rate, y: p.true_positive_rate })))),
      referenceLine("Random guessing", [{ x: 0, y: 0 }, { x: 1, y: 1 }]),
    ], "False positive rate", "True positive rate (recall)");

    lineChart("pr-chart", [
      ...names.map((name) => modelLine(name, metrics.models[name].pr_curve.map(
        (p) => ({ x: p.recall, y: p.precision })))),
      // random guessing gets a precision equal to the readmission rate
      referenceLine("Random guessing", [
        { x: 0, y: metrics.readmission_rate }, { x: 1, y: metrics.readmission_rate },
      ]),
    ], "Recall", "Precision");

    lineChart("calibration-chart", [
      ...names.map((name) => modelLine(name, metrics.models[name].calibration.map(
        (b) => ({ x: b.average_score, y: b.actual_rate })))),
      referenceLine("Perfect calibration", [{ x: 0, y: 0 }, { x: 1, y: 1 }]),
    ], "Average risk score", "Actually readmitted");
  }

  function showSummary(metrics) {
    const parts = Object.entries(metrics.models).map(([name, m]) =>
      `${MODELS[name].label}: ROC AUC ${m.roc_auc}, PR AUC ${m.pr_auc}`);
    summary.textContent =
      `${metrics.test_patients.toLocaleString()} test patients, ` +
      `${(metrics.readmission_rate * 100).toFixed(1)}% readmitted. ` + parts.join(". ") + ".";
  }

  async function updateThreshold() {
    const t = Number(slider.value);
    sliderValue.textContent = t.toFixed(2);
    updatePatientFlag();
    try {
      const result = await getJson(`/metrics/threshold?t=${t}`);
      rows.innerHTML = "";
      for (const [name, c] of Object.entries(result.models)) {
        const row = rows.insertRow();
        for (const value of [MODELS[name].label, c.flagged, c.caught, c.missed, c.false_alarms]) {
          row.insertCell().textContent = value.toLocaleString();
        }
      }
    } catch (error) {
      showMessage(error.message, "error");
    }
  }

  // "Would this patient be flagged?" compares their score with the slider
  function updatePatientFlag() {
    if (patientScore.value === "") {
      patientFlag.textContent = "";
      return;
    }
    const score = Number(patientScore.value);
    const t = Number(slider.value);
    const flagged = score >= t;
    patientFlag.textContent = flagged
      ? `Flagged: score ${score} is at or above the threshold ${t.toFixed(2)}.`
      : `Not flagged: score ${score} is below the threshold ${t.toFixed(2)}.`;
    patientFlag.className = flagged ? "metrics-flag metrics-flag-yes" : "metrics-flag metrics-flag-no";
  }

  // Lets other pages fill in a patient's score, e.g. after calling /predict
  function showPatientScore(score) {
    patientScore.value = score;
    updatePatientFlag();
  }

  async function load() {
    if (typeof Chart === "undefined") {
      showMessage("The chart library didn't load. Check your internet connection and reload.", "error");
      return;
    }
    try {
      const metrics = await getJson("/metrics");
      showSummary(metrics);
      drawCharts(metrics);
      await updateThreshold();
    } catch (error) {
      showMessage(error.message, "error");
    }
  }

  slider.addEventListener("input", updateThreshold);
  patientScore.addEventListener("input", updatePatientFlag);
  load();
  window.showPatientScore = showPatientScore;
})();
