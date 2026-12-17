from pathlib import Path
import warnings

import joblib
import pandas as pd
import streamlit as st

# -------------------------------------------------------------------
# Page configuration
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Student Mark Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_regression_model.pkl"

# These are the predictors used in the training notebook.
# G1, G2 and G3 were excluded from X in the notebook:
# X = df.drop(columns=["G1", "G2", "G3"])
FEATURE_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "guardian",
    "traveltime", "studytime", "failures", "schoolsup", "famsup",
    "paid", "activities", "nursery", "higher", "internet", "romantic",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]


# -------------------------------------------------------------------
# Model loading
# -------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trained model...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}\n"
            "Place best_regression_model.pkl inside the models folder."
        )
    # The model must be loaded with the same compatible scikit-learn
    # version used when it was trained. See requirements.txt.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(MODEL_PATH)


def build_input(
    school, sex, age, address, famsize, pstatus, medu, fedu,
    mjob, fjob, reason, guardian, traveltime, studytime, failures,
    schoolsup, famsup, paid, activities, nursery, higher, internet,
    romantic, famrel, freetime, goout, dalc, walc, health, absences,
):
    return pd.DataFrame([{
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": pstatus,
        "Medu": medu,
        "Fedu": fedu,
        "Mjob": mjob,
        "Fjob": fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": dalc,
        "Walc": walc,
        "health": health,
        "absences": absences,
    }], columns=FEATURE_COLUMNS)


# -------------------------------------------------------------------
# Header and sidebar
# -------------------------------------------------------------------
st.title("🎓 Student Final Mark Prediction")
st.markdown(
    "Estimate a student's **Portuguese subject final grade (G3)** "
    "using the student's demographic, family, school and lifestyle details."
)

with st.sidebar:
    st.header("About this app")
    st.write(
        "This app uses your saved regression pipeline. The preprocessing "
        "steps and regression estimator are bundled in the model file."
    )
    st.divider()
    st.caption("Target: G3 (final grade)")
    st.caption("Dataset: UCI Student Performance, Portuguese course")
    st.caption("Expected grade scale: 0 to 20")
    st.warning(
        "This is a machine-learning estimate, not an official grade or "
        "a substitute for a teacher's assessment."
    )

try:
    model = load_model()
except Exception as exc:
    st.error("The trained model could not be loaded.")
    st.code(str(exc))
    st.info(
        "Check that the model file exists and that your deployment "
        "dependencies match the versions used during model training."
    )
    st.stop()


# -------------------------------------------------------------------
# Input form
# -------------------------------------------------------------------
with st.form("student_details_form"):
    st.subheader("1. Student and family details")
    c1, c2, c3 = st.columns(3)

    with c1:
        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Gender", ["F", "M"])
        age = st.number_input("Age", 15, 22, 17)
        address = st.selectbox("Home address type", ["U", "R"])
    with c2:
        famsize = st.selectbox("Family size", ["GT3", "LE3"])
        pstatus = st.selectbox("Parents' cohabitation status", ["T", "A"])
        medu = st.selectbox("Mother's education level", [0, 1, 2, 3, 4], index=2)
        fedu = st.selectbox("Father's education level", [0, 1, 2, 3, 4], index=2)
    with c3:
        mjob = st.selectbox("Mother's job", ["at_home", "health", "other", "services", "teacher"])
        fjob = st.selectbox("Father's job", ["at_home", "health", "other", "services", "teacher"])
        reason = st.selectbox("Reason for choosing this school", ["course", "home", "reputation", "other"])
        guardian = st.selectbox("Student's guardian", ["mother", "father", "other"])

    st.divider()
    st.subheader("2. Academic and school support")
    c4, c5, c6 = st.columns(3)

    with c4:
        traveltime = st.selectbox("Travel time to school", [1, 2, 3, 4], index=1)
        studytime = st.selectbox("Weekly study time", [1, 2, 3, 4], index=1)
        failures = st.number_input("Past class failures", 0, 4, 0)
    with c5:
        schoolsup = st.selectbox("Extra educational support", ["no", "yes"])
        famsup = st.selectbox("Family educational support", ["yes", "no"])
        paid = st.selectbox("Extra paid classes", ["no", "yes"])
    with c6:
        activities = st.selectbox("Extra-curricular activities", ["yes", "no"])
        nursery = st.selectbox("Attended nursery school", ["yes", "no"])
        higher = st.selectbox("Wants to pursue higher education", ["yes", "no"])
        internet = st.selectbox("Internet access at home", ["yes", "no"])
        romantic = st.selectbox("In a romantic relationship", ["no", "yes"])

    st.divider()
    st.subheader("3. Lifestyle and attendance")
    c7, c8, c9 = st.columns(3)

    with c7:
        famrel = st.slider("Family relationship quality", 1, 5, 4)
        freetime = st.slider("Free time after school", 1, 5, 3)
    with c8:
        goout = st.slider("Going out with friends", 1, 5, 3)
        dalc = st.slider("Workday alcohol consumption", 1, 5, 1)
        walc = st.slider("Weekend alcohol consumption", 1, 5, 1)
    with c9:
        health = st.slider("Self-reported health status", 1, 5, 3)
        absences = st.number_input("Number of school absences", 0, 93, 4)

    st.caption(
        "Note: G1 and G2 are intentionally not requested. Your training "
        "notebook removed G1 and G2 from the model input features."
    )
    submitted = st.form_submit_button(
        "Predict final mark", type="primary", use_container_width=True
    )


# -------------------------------------------------------------------
# Prediction
# -------------------------------------------------------------------
if submitted:
    student_df = build_input(
        school, sex, age, address, famsize, pstatus, medu, fedu,
        mjob, fjob, reason, guardian, traveltime, studytime, failures,
        schoolsup, famsup, paid, activities, nursery, higher, internet,
        romantic, famrel, freetime, goout, dalc, walc, health, absences,
    )

    try:
        # Preserve the exact feature order expected by the fitted pipeline.
        expected = getattr(model, "feature_names_in_", None)
        if expected is not None:
            expected = list(expected)
            missing = [col for col in expected if col not in student_df.columns]
            if missing:
                st.error("Required model features are missing: " + ", ".join(missing))
                st.stop()
            student_df = student_df.loc[:, expected]
        elif hasattr(model, "n_features_in_") and model.n_features_in_ != len(student_df.columns):
            st.error(
                "The number of input features does not match the trained model. "
                "Please verify the model and training notebook."
            )
            st.stop()

        prediction = float(model.predict(student_df)[0])

        st.divider()
        st.subheader("4. Prediction result")
        metric_col, status_col = st.columns([1, 2])
        with metric_col:
            st.metric("Predicted final mark", f"{prediction:.2f} / 20")
        with status_col:
            if 0 <= prediction <= 20:
                st.success("The estimate is within the dataset's 0–20 grade scale.")
            else:
                st.warning(
                    "The model returned a value outside 0–20. "
                    "The value is shown as returned and has not been clipped."
                )

        st.progress(max(0.0, min(prediction / 20.0, 1.0)))
        st.markdown("**Student input summary**")
        st.dataframe(student_df, use_container_width=True, hide_index=True)

        st.download_button(
            "Download prediction input (CSV)",
            data=student_df.to_csv(index=False).encode("utf-8"),
            file_name="student_prediction_input.csv",
            mime="text/csv",
        )

    except Exception as exc:
        st.error("Prediction failed.")
        st.exception(exc)

st.divider()
st.caption(
    "Student Mark Prediction | Streamlit application | "
    "For educational and demonstration purposes"
)
