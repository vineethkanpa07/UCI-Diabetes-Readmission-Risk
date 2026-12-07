(function () {
  const AGE_GROUPS = [
    "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
    "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)",
  ];

  const ADMISSION_TYPES = {
    1: "Emergency",
    2: "Urgent",
    3: "Elective",
    4: "Newborn",
    5: "Not Available",
    6: "NULL",
    7: "Trauma Center",
    8: "Not Mapped",
  };

  const PRIOR_INPATIENT = { "0": "None", "1": "One", "2+": "Two or more" };

  const GENDERS = ["Female", "Male"];

  const form = document.getElementById("cohort-form");
  const message = document.getElementById("cohort-message");
  const chartBox = document.getElementById("cohort-chart-box");
  const summary = document.getElementById("cohort-summary");

  let chart = null;

  function fillSelect(select, options) {
    select.add(new Option("Any", ""));
    for (const [value, label] of options) {
      select.add(new Option(label, value));
    }
  }

  function setupForm() {
    fillSelect(document.getElementById("cohort-age"), AGE_GROUPS.map((age) => [age, age.slice(1, -1)]));
    fillSelect(document.getElementById("cohort-admission"), Object.entries(ADMISSION_TYPES));
    fillSelect(document.getElementById("cohort-prior"), Object.entries(PRIOR_INPATIENT));
    fillSelect(document.getElementById("cohort-gender"), GENDERS.map((gender) => [gender, gender]));
  }

  function priorInpatientBucket(count) {
    if (count === 0) return "0";
    if (count === 1) return "1";
    return "2+";
  }

  function patientToFilters(patient) {
    const filters = {};
    if (AGE_GROUPS.includes(patient.age)) {
      filters.age = patient.age;
    }
    if (Object.hasOwn(ADMISSION_TYPES, patient.admission_type_id)) {
      filters.admission_type_id = String(patient.admission_type_id);
    }
    const inpatient = Number(patient.number_inpatient);
    if (patient.number_inpatient != null && Number.isInteger(inpatient) && inpatient >= 0) {
      filters.prior_inpatient = priorInpatientBucket(inpatient);
    }
    if (GENDERS.includes(patient.gender)) {
      filters.gender = patient.gender;
    }
    return filters;
  }

  function setForm(filters) {
    for (const select of form.querySelectorAll("select")) {
      select.value = filters[select.name] ?? "";
    }
  }

  function readForm() {
    return Object.fromEntries(new FormData(form));
  }

  function errorText(status, body) {
    if (status === 400 && typeof body.detail === "string") return body.detail;
    if (status === 422) return "One of the filters has a value the API doesn't accept.";
    return `The cohort request failed (status ${status}).`;
  }

  async function fetchCohort(filters) {
    const params = new URLSearchParams();
    for (const [name, value] of Object.entries(filters)) {
      if (value !== "" && value != null) params.append(name, value);
    }
    const response = await fetch(`/cohort?${params}`);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(errorText(response.status, body));
    return body;
  }

  function showMessage(text, kind) {
    message.textContent = text;
    message.className = `cohort-message cohort-message-${kind}`;
    message.hidden = false;
  }

  function hideMessage() {
    message.hidden = true;
  }

  function toPercent(rate) {
    return Math.round(rate * 1000) / 10;
  }

  function formatPercent(value) {
    return `${value.toFixed(1)}%`;
  }

  function drawChart(cohortRate, overallRate) {
    const values = [toPercent(cohortRate), toPercent(overallRate)];
    chartBox.hidden = false;
    if (chart) {
      chart.data.datasets[0].data = values;
      chart.update();
      return;
    }
    chart = new Chart(document.getElementById("cohort-chart"), {
      type: "bar",
      data: {
        labels: ["Similar patients", "All patients"],
        datasets: [{
          data: values,
          backgroundColor: ["#2563eb", "#94a3b8"],
          borderRadius: 6,
          maxBarThickness: 90,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (item) => `${formatPercent(item.parsed.y)} readmitted within 30 days` } },
        },
        scales: {
          y: {
            beginAtZero: true,
            title: { display: true, text: "Readmitted within 30 days" },
            ticks: { callback: (value) => `${value}%` },
          },
        },
      },
    });
  }

  function hideChart() {
    chartBox.hidden = true;
  }

  function renderCohort(result) {
    const size = result.cohort_size.toLocaleString();
    const cached = result.cache_hit ? " (from cache)" : "";

    if (result.cohort_size === 0) {
      hideChart();
      showMessage("No patients match these filters.", "info");
      summary.textContent = "";
      return;
    }

    drawChart(result.cohort_readmission_rate, result.overall_readmission_rate);
    summary.textContent =
      `${formatPercent(toPercent(result.cohort_readmission_rate))} of ${size} similar patients were readmitted, ` +
      `compared with ${formatPercent(toPercent(result.overall_readmission_rate))} of all patients.${cached}`;

    if (result.small_cohort) {
      showMessage(`Only ${size} patients match, so this rate may not be reliable.`, "warning");
    } else {
      hideMessage();
    }
  }

  async function compare(filters) {
    if (typeof Chart === "undefined") {
      showMessage("The chart library didn't load. Check your internet connection and reload.", "error");
      return;
    }
    try {
      renderCohort(await fetchCohort(filters));
    } catch (error) {
      hideChart();
      summary.textContent = "";
      showMessage(error.message, "error");
    }
  }

  async function showCohort(patient) {
    const filters = patientToFilters(patient);
    setForm(filters);
    await compare(filters);
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    compare(readForm());
  });

  setupForm();
  window.showCohort = showCohort;
  window.patientToFilters = patientToFilters;
})();
