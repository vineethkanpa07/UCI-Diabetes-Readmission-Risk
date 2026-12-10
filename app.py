# app.py
# streamlit ui for the readmission api
# start the api first (uvicorn main:app --reload) then run: streamlit run app.py
# everything goes through ui/api_client.py, the app never touches the database or model directly
from pathlib import Path

import pandas as pd
import streamlit as st

from ui.api_client import ApiClient, ApiError
from ui.helpers import (
    ADMISSION_TYPES,
    AGE_GROUPS,
    FEATURES,
    GENDERS,
    MODEL_LABELS,
    OUTCOMES,
    PRIOR_INPATIENT,
    curve_table,
    patient_to_cohort_filters,
    patient_to_features,
    would_be_flagged,
)

DATA_CSV = Path(__file__).parent / "data" / "raw" / "diabetic_data.csv"

# Starting values for the prediction form (a typical patient).
DEFAULT_FEATURES = {
    "age": "[70-80)",
    "time_in_hospital": 4,
    "num_lab_procedures": 44,
    "num_medications": 15,
    "number_outpatient": 0,
    "number_emergency": 0,
    "number_inpatient": 0,
    "number_diagnoses": 8,
    "discharge_disposition_id": 1,
}

FEATURE_LABELS = {
    "age": "Age",
    "time_in_hospital": "Days in hospital",
    "num_lab_procedures": "Lab tests",
    "num_medications": "Medications",
    "number_outpatient": "Outpatient visits (past year)",
    "number_emergency": "Emergency visits (past year)",
    "number_inpatient": "Hospital stays (past year)",
    "number_diagnoses": "Number of diagnoses",
    "discharge_disposition_id": "Discharge disposition id (1 = home)",
}

# Smallest value each number allows (same as PatientFeatures in src/models.py).
FEATURE_MINIMUMS = {"time_in_hospital": 1, "number_diagnoses": 1, "discharge_disposition_id": 1}

st.set_page_config(page_title="Diabetes Readmission Risk", layout="wide")

# One client per browser session. Tests put their own client here first.
if "client" not in st.session_state:
    st.session_state["client"] = ApiClient()
client = st.session_state["client"]

# Widget starting values. Setting them here (not with value=) lets loading a
# patient change them later.
for column, value in DEFAULT_FEATURES.items():
    st.session_state.setdefault(f"f_{column}", value)
for name in ["c_age", "c_admission_type_id", "c_prior_inpatient", "c_gender"]:
    st.session_state.setdefault(name, None)


# --- loading a patient (used by the buttons in "Find a patient") ---

def load_patient(encounter_id):
    """Fetch one encounter and copy its values into the other panels' inputs."""
    st.session_state["patient_error"] = None
    try:
        patient = client.get_encounter(encounter_id)
    except ApiError as error:
        st.session_state["patient_error"] = str(error)
        return

    st.session_state["patient"] = patient
    for column, value in patient_to_features(patient).items():
        st.session_state[f"f_{column}"] = value
    for name, value in patient_to_cohort_filters(patient).items():
        st.session_state[f"c_{name}"] = value


# --- sidebar: setup steps ---

def run_setup_step(label, step):
    """Run one setup call and remember a message to show."""
    try:
        result = step()
        st.session_state["setup_message"] = ("success", f"{label}: done", result)
    except ApiError as error:
        st.session_state["setup_message"] = ("error", f"{label} failed: {error}", None)
        return False
    return True


def upload_data():
    uploaded = st.session_state.get("upload_file")
    if uploaded is not None:
        return client.upload(uploaded.name, uploaded.getvalue())
    return client.upload(DATA_CSV.name, DATA_CSV.read_bytes())


def setup_everything():
    for label, step in [("Upload", upload_data), ("Process", client.process), ("Train", client.train)]:
        if not run_setup_step(label, step):
            return


def show_sidebar():
    st.sidebar.header("Setup")
    try:
        health = client.health()
    except ApiError as error:
        st.sidebar.error(str(error))
        st.error(f"The app needs the API running. {error}")
        st.stop()
    st.sidebar.success(f"API connected (version {health['version']})")

    st.sidebar.caption(
        "Run once, in order: upload the data, clean it, then train the models. "
        "Uses data/raw/diabetic_data.csv unless you pick another file."
    )
    st.sidebar.file_uploader("Other CSV (optional)", type="csv", key="upload_file")
    if st.sidebar.button("Set up everything", type="primary"):
        setup_everything()
    with st.sidebar.expander("Or one step at a time"):
        if st.button("1. Upload data"):
            run_setup_step("Upload", upload_data)
        if st.button("2. Process (clean)"):
            run_setup_step("Process", client.process)
        if st.button("3. Train models"):
            run_setup_step("Train", client.train)

    message = st.session_state.get("setup_message")
    if message:
        kind, text, result = message
        if kind == "success":
            st.sidebar.success(text)
            with st.sidebar.expander("Details"):
                st.json(result)
        else:
            st.sidebar.error(text)


# --- tab 1 (Rohan): find a patient ---

def show_lookup():
    st.subheader("Find a patient")
    st.caption("Search the stored encounters, then load one to fill in the other panels.")

    columns = st.columns(5)
    age = columns[0].selectbox("Age", [None] + AGE_GROUPS, format_func=lambda v: v or "Any")
    gender = columns[1].selectbox("Gender", [None] + GENDERS, format_func=lambda v: v or "Any")
    admission = columns[2].selectbox(
        "Admission type", [None] + list(ADMISSION_TYPES),
        format_func=lambda v: "Any" if v is None else ADMISSION_TYPES[v],
    )
    prior = columns[3].selectbox(
        "Prior hospital stays", [None] + list(PRIOR_INPATIENT),
        format_func=lambda v: "Any" if v is None else PRIOR_INPATIENT[v],
    )
    outcome = columns[4].selectbox(
        "Real outcome", [None] + list(OUTCOMES),
        format_func=lambda v: "Any" if v is None else OUTCOMES[v],
    )
    test_only = st.checkbox(
        "Only patients the model never trained on (test set)", value=True,
        help="Their risk score is a fair test of the model. Needs a trained model.",
    )
    limit = st.slider("How many to show", 5, 50, 10, step=5)

    if st.button("Search"):
        try:
            st.session_state["lookup"] = client.lookup(
                age=age, gender=gender, admission_type_id=admission,
                prior_inpatient=prior, readmitted=outcome,
                test_set_only=test_only, limit=limit,
            )
            st.session_state["lookup_error"] = None
        except ApiError as error:
            st.session_state["lookup"] = None
            st.session_state["lookup_error"] = str(error)

    if st.session_state.get("lookup_error"):
        st.error(st.session_state["lookup_error"])

    results = st.session_state.get("lookup")
    if results is not None:
        rows = results["data"]
        st.write(f"Showing {len(rows)} of {results['total_matches']:,} matching patients.")
        if rows:
            table = pd.DataFrame(rows)
            table["readmitted"] = table["readmitted"].map(OUTCOMES)
            table = table[["encounter_id", "age", "gender", "admission_type", "number_inpatient", "readmitted"]]
            table.columns = ["Encounter", "Age", "Gender", "Admission type", "Prior stays", "Real outcome"]
            st.dataframe(table, hide_index=True)

            pick_column, button_column = st.columns([3, 1])
            picked = pick_column.selectbox("Pick a patient", [row["encounter_id"] for row in rows], key="pick_id")
            if button_column.button("Load patient"):
                load_patient(picked)

    with st.expander("Or load by encounter ID"):
        typed_id = st.number_input("Encounter ID", min_value=1, step=1, value=None)
        if typed_id is not None and st.button("Load this ID"):
            load_patient(int(typed_id))

    if st.session_state.get("patient_error"):
        st.error(st.session_state["patient_error"])

    show_patient_details()


def show_patient_details():
    patient = st.session_state.get("patient")
    if not patient:
        return

    st.divider()
    st.subheader(f"Patient: encounter {patient['encounter_id']}")
    labels = patient["labels"]
    columns = st.columns(4)
    columns[0].metric("Age", patient["age"])
    columns[1].metric("Gender", patient["gender"])
    columns[2].metric("Days in hospital", patient["time_in_hospital"])
    columns[3].metric("Hospital stays (past year)", patient["number_inpatient"])
    st.write(f"**Admission type:** {labels['admission_type_id']}")
    st.write(f"**Admitted from:** {labels['admission_source_id']}")
    st.write(f"**Discharged to:** {labels['discharge_disposition_id']}")
    st.write(f"**Real outcome:** {OUTCOMES.get(patient['readmitted'], patient['readmitted'])}")

    if patient["in_test_set"] is True:
        st.success("The model never trained on this patient, so its risk score is a fair test.")
    elif patient["in_test_set"] is False:
        st.warning("The model was trained on this patient, so its risk score will look better than it really is.")
    else:
        st.info("Train the model to see whether this patient is in the test set.")

    with st.expander("All stored fields"):
        st.json(patient)


# --- tab 2 (Tommy): risk prediction ---

def show_prediction():
    st.subheader("Readmission risk")
    st.caption("Filled in from the loaded patient. Change any value to see how the score moves.")

    # The score goes in this box above the form, but is filled in after the
    # form is drawn (it needs the form's values).
    result_box = st.container()

    with st.expander("Patient values", expanded=True):
        st.selectbox(FEATURE_LABELS["age"], AGE_GROUPS, key="f_age")
        for column in FEATURES[1:]:
            st.number_input(
                FEATURE_LABELS[column], min_value=FEATURE_MINIMUMS.get(column, 0), step=1, key=f"f_{column}"
            )

    features = {column: st.session_state[f"f_{column}"] for column in FEATURES}
    with result_box:
        show_risk_result(features)


def show_risk_result(features):
    try:
        prediction = client.predict(features)
    except ApiError as error:
        st.session_state["risk_score"] = None
        st.error(error)
        return

    score = prediction["risk_score"]
    st.session_state["risk_score"] = score
    st.metric("Risk score", f"{score:.2f}", help="From the logistic regression model, 0 to 1")
    level = prediction["risk_level"]
    message = f"Risk level: **{level}**"
    if level == "high":
        st.error(message)
    elif level == "medium":
        st.warning(message)
    else:
        st.success(message)

    patient = st.session_state.get("patient")
    if patient and patient_to_features(patient) == features:
        st.caption(f"What really happened: {OUTCOMES.get(patient['readmitted'], patient['readmitted'])}")

    factors = prediction.get("top_factors")
    if factors is None:
        st.caption("This version of the API doesn't explain its predictions yet.")
    elif not factors:
        st.caption("Nothing about this patient raised the score much above a typical patient.")
    else:
        st.write("**What raised the risk** (how much lower the score would be with a typical value):")
        chart = pd.DataFrame({
            "factor": [f"{f['label']}: {f['value']} (typical {f['typical_value']})" for f in factors],
            "effect": [f["effect"] for f in factors],
        })
        st.bar_chart(chart, x="factor", y="effect", horizontal=True)


# --- tab 2 (Madhav): similar patients ---

def show_cohort():
    st.subheader("Similar patients")
    st.caption("30-day readmission rate of patients like this one, compared with everyone.")

    st.selectbox("Age", [None] + AGE_GROUPS, format_func=lambda v: v or "Any", key="c_age")
    st.selectbox(
        "Admission type", [None] + list(ADMISSION_TYPES),
        format_func=lambda v: "Any" if v is None else ADMISSION_TYPES[v], key="c_admission_type_id",
    )
    st.selectbox(
        "Prior hospital stays", [None] + list(PRIOR_INPATIENT),
        format_func=lambda v: "Any" if v is None else PRIOR_INPATIENT[v], key="c_prior_inpatient",
    )
    st.selectbox("Gender", [None] + GENDERS, format_func=lambda v: v or "Any", key="c_gender")

    try:
        cohort = client.cohort(
            age=st.session_state["c_age"],
            admission_type_id=st.session_state["c_admission_type_id"],
            prior_inpatient=st.session_state["c_prior_inpatient"],
            gender=st.session_state["c_gender"],
        )
    except ApiError as error:
        st.error(error)
        return

    if cohort["cohort_readmission_rate"] is None:
        st.warning("No patients match these filters.")
        return

    chart = pd.DataFrame({
        "group": ["Similar patients", "All patients"],
        "rate": [cohort["cohort_readmission_rate"] * 100, cohort["overall_readmission_rate"] * 100],
    })
    st.bar_chart(chart, x="group", y="rate", x_label="", y_label="Readmitted within 30 days (%)")
    st.write(
        f"{cohort['cohort_size']:,} similar patients: "
        f"{cohort['cohort_readmission_rate']:.1%} readmitted within 30 days, "
        f"vs {cohort['overall_readmission_rate']:.1%} overall."
    )
    if cohort["small_cohort"]:
        st.warning("Small group (under 30 patients), so this rate isn't reliable.")
    st.caption("Served from the cache" if cohort["cache_hit"] else "Computed fresh (now cached)")


# --- tab 3 (Vineeth): threshold and model performance ---

def show_metrics():
    st.subheader("Model performance")
    st.caption("Measured on the test patients, who the models never trained on.")
    try:
        metrics = client.metrics()
    except ApiError as error:
        st.error(error)
        return

    columns = st.columns(len(metrics["models"]) + 1)
    columns[0].metric("Test patients", f"{metrics['test_patients']:,}")
    columns[0].caption(f"{metrics['readmission_rate']:.1%} readmitted within 30 days")
    for column, (name, model) in zip(columns[1:], metrics["models"].items()):
        column.metric(f"{MODEL_LABELS.get(name, name)} ROC AUC", model["roc_auc"])
        column.caption(f"PR AUC {model['pr_auc']} (random guessing: {metrics['readmission_rate']:.3f})")

    st.markdown("#### Threshold")
    t = st.slider("Flag patients with a score at or above", 0.0, 1.0, 0.5, step=0.05)
    try:
        counts = client.threshold(t)
    except ApiError as error:
        st.error(error)
        return
    table = pd.DataFrame(counts["models"]).T
    table.index = [MODEL_LABELS.get(name, name) for name in table.index]
    table.columns = ["Flagged", "Caught", "Missed", "False alarms"]
    st.dataframe(table)
    st.caption(f"{counts['readmitted']:,} of the {counts['test_patients']:,} test patients were really readmitted.")

    score = st.session_state.get("risk_score")
    if score is None:
        st.info("Load a patient (or fill in the risk form) to see if they would be flagged.")
    elif would_be_flagged(score, t):
        st.error(f"This patient would be flagged: score {score:.2f} is at or above {t:.2f}.")
    else:
        st.success(f"This patient would not be flagged: score {score:.2f} is below {t:.2f}.")

    st.markdown("#### Curves")
    roc_tab, pr_tab, calibration_tab = st.tabs(["ROC curve", "Precision-recall curve", "Calibration"])
    diagonal = [{"x": 0, "y": 0}, {"x": 1, "y": 1}]
    with roc_tab:
        st.caption("Higher and further left is better. The Reference line is random guessing.")
        table = curve_table(metrics, "roc_curve", "false_positive_rate", "true_positive_rate")
        reference = pd.DataFrame(
            [{"model": "Reference", "false_positive_rate": p["x"], "true_positive_rate": p["y"]} for p in diagonal]
        )
        st.line_chart(
            pd.concat([table, reference]), x="false_positive_rate", y="true_positive_rate", color="model",
            x_label="False positive rate", y_label="True positive rate (recall)",
        )
    with pr_tab:
        st.caption(
            f"Of the patients flagged (precision), how many of the readmitted ones were caught (recall). "
            f"Random guessing gets {metrics['readmission_rate']:.0%} precision."
        )
        table = curve_table(metrics, "pr_curve", "recall", "precision")
        st.line_chart(table, x="recall", y="precision", color="model", x_label="Recall", y_label="Precision")
    with calibration_tab:
        st.caption(
            "If scores were true probabilities, the points would sit on the Reference line. "
            "Ours sit below it: the scores run high, so read them as a ranking, not a percent chance."
        )
        table = curve_table(metrics, "calibration", "average_score", "actual_rate")
        reference = pd.DataFrame(
            [{"model": "Reference", "average_score": p["x"], "actual_rate": p["y"]} for p in diagonal]
        )
        st.line_chart(
            pd.concat([table, reference]), x="average_score", y="actual_rate", color="model",
            x_label="Average risk score", y_label="Share really readmitted",
        )

    st.markdown("#### Risk levels")
    st.caption("How many test patients fall in each risk level, and how many of them were really readmitted.")
    rows = []
    for level, low, high in [("Low", 0.0, 0.4), ("Medium", 0.4, 0.6), ("High", 0.6, 1.0)]:
        try:
            band = client.score_range(low, high)
        except ApiError as error:
            st.error(error)
            return
        for name, result in band["models"].items():
            rows.append({
                "Model": MODEL_LABELS.get(name, name),
                "Level": f"{level} ({low:.1f}-{high:.1f})",
                "Patients": result["patients"],
                "Readmitted": result["readmitted"],
                "Rate": "-" if result["readmission_rate"] is None else f"{result['readmission_rate']:.1%}",
            })
    st.dataframe(pd.DataFrame(rows), hide_index=True)


# --- page ---

st.title("Diabetes Readmission Risk")
st.write(
    "Look up a diabetic patient, estimate their chance of coming back to the hospital "
    "within 30 days, compare them with similar patients, and see how well the model works."
)

show_sidebar()

lookup_tab, risk_tab, metrics_tab = st.tabs(
    ["1. Find a patient", "2. Risk and similar patients", "3. Model performance"]
)
with lookup_tab:
    show_lookup()
with risk_tab:
    risk_column, cohort_column = st.columns(2)
    with risk_column:
        show_prediction()
    with cohort_column:
        show_cohort()
with metrics_tab:
    show_metrics()
