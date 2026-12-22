from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve, precision_recall_curve
)


# =========================================================
# CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="GlucoSense | Diabetes MLP",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Diabetes_prediction.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "diabetes_mlp_model.keras"
IMPUTER_PATH = MODEL_DIR / "diabetes_imputer.joblib"
SCALER_PATH = MODEL_DIR / "diabetes_scaler.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

DEFAULT_FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]
TARGET = "Diagnosis"


# =========================================================
# VISUAL STYLE
# =========================================================
st.markdown("""
<style>
    .block-container {max-width: 1440px; padding-top: 1.6rem; padding-bottom: 3rem;}
    .hero {
        padding: 1.7rem 1.9rem; border-radius: 18px; margin-bottom: 1.1rem;
        background: linear-gradient(115deg, #101d35 0%, #173c59 55%, #126e75 100%);
        border: 1px solid rgba(255,255,255,.10);
    }
    .hero h1 {color: #ffffff; font-size: 2.25rem; margin: 0 0 .35rem 0;}
    .hero p {color: #d6e6f2; margin: 0; font-size: 1rem;}
    .eyebrow {color: #72e2d0; text-transform: uppercase; letter-spacing: .12em;
              font-size: .72rem; font-weight: 700; margin-bottom: .55rem;}
    .section-note {color: #9aa9bb; font-size: .9rem; margin-top: -.45rem;}
    div[data-testid="stMetric"] {
        background: #172235; border: 1px solid #293b53; padding: 1rem;
        border-radius: 14px;
    }
    div[data-testid="stMetricLabel"] {color: #aebdd0;}
    div[data-testid="stMetricValue"] {color: #f4f8fc;}
    .mini-card {
        background: #172235; border: 1px solid #293b53; padding: 1rem 1.1rem;
        border-radius: 14px; min-height: 105px;
    }
    .mini-card .label {color: #9fb0c4; font-size: .82rem;}
    .mini-card .value {color: #f5f8fc; font-size: 1.35rem; font-weight: 700; margin-top: .35rem;}
    .notice {
        border-left: 4px solid #55b8aa; background: rgba(35,105,101,.16);
        padding: .75rem 1rem; border-radius: 8px; color: #d9e8ed; font-size: .88rem;
    }
    .stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] {
        border-radius: 10px; font-weight: 650;
    }
    div[data-testid="stTabs"] button {font-weight: 650;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL AND PREPROCESSING
# =========================================================
@st.cache_resource
def load_model_artifacts():
    required = [MODEL_PATH, IMPUTER_PATH, SCALER_PATH, METADATA_PATH]
    missing = [p.name for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing model files: " + ", ".join(missing))

    net = tf.keras.models.load_model(MODEL_PATH)
    imp = joblib.load(IMPUTER_PATH)
    scale = joblib.load(SCALER_PATH)

    with METADATA_PATH.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    feature_list = list(meta.get("features", DEFAULT_FEATURES))
    if len(feature_list) != 8:
        raise ValueError("Model metadata must contain eight input features.")

    # Repair only when saved preprocessing objects are unfitted.
    if not hasattr(imp, "statistics_") or not hasattr(scale, "mean_"):
        if not DATA_PATH.is_file():
            raise FileNotFoundError(
                "Preprocessing files are unfitted. Place the labelled CSV at "
                "data/Diabetes_prediction.csv and restart the app."
            )
        train_x, _, _, _ = get_training_test_split(DATA_PATH, feature_list)
        imp = SimpleImputer(strategy="median")
        scale = StandardScaler()
        train_imp = imp.fit_transform(train_x)
        scale.fit(train_imp)
        joblib.dump(imp, IMPUTER_PATH)
        joblib.dump(scale, SCALER_PATH)

    return net, imp, scale, meta, feature_list


def get_training_test_split(csv_path, feature_list):
    frame = pd.read_csv(csv_path)
    cols = list(feature_list) + [TARGET]  # list is important for pandas column selection
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError("Dataset columns missing: " + ", ".join(missing))

    frame = frame.loc[:, cols].copy()
    for c in cols:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")

    frame = frame.dropna(subset=[TARGET]).copy()
    if not set(frame[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Diagnosis must contain only 0 and 1.")

    for c in feature_list:
        frame.loc[frame[c] < 0, c] = np.nan

    frame = frame.drop_duplicates().reset_index(drop=True)
    X = frame.loc[:, list(feature_list)].copy()
    y = frame[TARGET].astype(int).copy()

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, _, _, _ = train_test_split(
        X_train_full, y_train_full, test_size=0.20,
        random_state=42, stratify=y_train_full
    )
    return X_train, X_test, y_test


@st.cache_data
def calculate_test_metrics(csv_path, feature_tuple, model_threshold, file_modified):
    # Convert tuple to list before pandas indexing. The file timestamp invalidates cache
    # when the dataset is updated.
    feature_list = list(feature_tuple)
    train_x, test_x, test_y = get_training_test_split(csv_path, feature_list)

    # Recreate preprocessing from the notebook's training partition to ensure
    # this evaluation uses the exact same fitting split and transformations.
    eval_imputer = SimpleImputer(strategy="median")
    eval_scaler = StandardScaler()
    train_imp = eval_imputer.fit_transform(train_x)
    eval_scaler.fit(train_imp)

    test_imp = eval_imputer.transform(test_x)
    test_scaled = eval_scaler.transform(test_imp)

    probs = model.predict(test_scaled, verbose=0).reshape(-1)
    preds = (probs >= float(model_threshold)).astype(int)

    scores = {
        "Accuracy": accuracy_score(test_y, preds),
        "Precision": precision_score(test_y, preds, zero_division=0),
        "Recall": recall_score(test_y, preds, zero_division=0),
        "F1-score": f1_score(test_y, preds, zero_division=0),
        "ROC-AUC": roc_auc_score(test_y, probs),
        "PR-AUC": average_precision_score(test_y, probs),
    }
    return test_y.to_numpy(), probs, preds, scores


def predict_rows(input_df):
    clean = input_df.loc[:, feature_names].copy()
    for col in feature_names:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
        clean.loc[clean[col] < 0, col] = np.nan

    transformed = scaler.transform(imputer.transform(clean))
    probability = model.predict(transformed, verbose=0).reshape(-1)
    threshold = float(metadata.get("threshold", 0.50))
    labels = (probability >= threshold).astype(int)

    result = clean.reset_index(drop=True).copy()
    result.insert(0, "Record", np.arange(1, len(result) + 1))
    result["Predicted_Class"] = labels
    result["Prediction"] = np.where(labels == 1, "Positive class", "Negative class")
    result["Model_Score (%)"] = np.round(probability * 100, 2)
    return result, probability, labels, threshold


# =========================================================
# LOAD ARTIFACTS AND HEADER
# =========================================================
st.markdown("""
<div class="hero">
  <div class="eyebrow">Machine learning • Health analytics demo</div>
  <h1>🩺 GlucoSense</h1>
  <p>Diabetes prediction powered by a Multi-Layer Perceptron neural network</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="notice">For educational demonstration only. This model is not '
    'a medical device and must not be used to diagnose diabetes or guide care. '
    'Please consult a qualified healthcare professional.</div>',
    unsafe_allow_html=True,
)

try:
    model, imputer, scaler, metadata, feature_names = load_model_artifacts()
except Exception as exc:
    st.error(f"Unable to load the trained model: {exc}")
    st.code(
        "project/\n"
        "├── app.py\n"
        "├── data/Diabetes_prediction.csv\n"
        "└── models/\n"
        "    ├── diabetes_mlp_model.keras\n"
        "    ├── diabetes_imputer.joblib\n"
        "    ├── diabetes_scaler.joblib\n"
        "    └── model_metadata.json"
    )
    st.stop()

st.caption(
    f"Loaded model: **{metadata.get('model_name', 'MLP Model')}**  ·  "
    f"Input variables: **{len(feature_names)}**  ·  "
    f"Threshold: **{float(metadata.get('threshold', 0.5)):.2f}**"
)


# =========================================================
# MODEL PERFORMANCE
# =========================================================
st.header("Model performance")
st.markdown(
    '<p class="section-note">Evaluation on the held-out labelled test split from your dataset.</p>',
    unsafe_allow_html=True,
)

if DATA_PATH.is_file():
    try:
        y_test, test_prob, test_pred, metrics = calculate_test_metrics(
            str(DATA_PATH),
            tuple(feature_names),
            float(metadata.get("threshold", 0.50)),
            DATA_PATH.stat().st_mtime,
        )

        metric_cols = st.columns(6)
        for col, (metric_name, metric_value) in zip(metric_cols, metrics.items()):
            col.metric(metric_name, f"{metric_value * 100:.1f}%")

        left, right = st.columns(2)
        with left:
            st.subheader("Performance scorecard")
            metric_df = pd.DataFrame(
                {"Score": list(metrics.values())},
                index=list(metrics.keys()),
            )
            st.bar_chart(metric_df, y="Score", y_label="Score (0–1)")
        with right:
            st.subheader("Confusion matrix")
            fig, ax = plt.subplots(figsize=(5.4, 4.1))
            ConfusionMatrixDisplay.from_predictions(
                y_test, test_pred,
                display_labels=["Class 0", "Class 1"],
                cmap="Blues", values_format="d", ax=ax, colorbar=False,
            )
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("Actual label")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        left, right = st.columns(2)
        with left:
            st.subheader("ROC curve")
            fpr, tpr, _ = roc_curve(y_test, test_prob)
            fig, ax = plt.subplots(figsize=(5.4, 4))
            ax.plot(fpr, tpr, linewidth=2, label=f"MLP AUC = {metrics['ROC-AUC']:.3f}")
            ax.plot([0, 1], [0, 1], "--", color="#888888", label="Random baseline")
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.legend()
            ax.grid(alpha=.2)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with right:
            st.subheader("Precision–recall curve")
            p, r, _ = precision_recall_curve(y_test, test_prob)
            fig, ax = plt.subplots(figsize=(5.4, 4))
            ax.plot(r, p, linewidth=2, label=f"PR-AUC = {metrics['PR-AUC']:.3f}")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.legend()
            ax.grid(alpha=.2)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with st.expander("What do these metrics mean?"):
            st.write(
                "- **Accuracy:** overall proportion of correct predictions.\n"
                "- **Precision:** among positive predictions, the proportion that are correct.\n"
                "- **Recall:** among actual positive cases, the proportion detected.\n"
                "- **F1-score:** harmonic mean of precision and recall.\n"
                "- **ROC-AUC / PR-AUC:** threshold-independent measures of ranking performance."
            )
            st.caption(
                "These scores describe this dataset's test split only. They do not "
                "establish clinical validity or guarantee performance on other populations."
            )

    except Exception as exc:
        st.warning(f"Model metrics are temporarily unavailable: {exc}")
        st.caption(
            "Check that the dataset columns, saved model and notebook preprocessing "
            "configuration match. No placeholder performance scores are displayed."
        )
else:
    st.info("Add data/Diabetes_prediction.csv to display measured test-set performance.")


# =========================================================
# PREDICTION WORKSPACE
# =========================================================
st.divider()
st.header("Prediction workspace")
st.markdown(
    '<p class="section-note">Predict one record or upload a CSV to score multiple records.</p>',
    unsafe_allow_html=True,
)

single_tab, bulk_tab = st.tabs(["👤  Single prediction", "📁  Bulk prediction"])

if "prediction_table" not in st.session_state:
    st.session_state.prediction_table = None
if "prediction_probs" not in st.session_state:
    st.session_state.prediction_probs = None

with single_tab:
    with st.form("single_prediction_form"):
        c1, c2 = st.columns(2)
        vals = {}
        with c1:
            vals["Pregnancies"] = st.number_input("Pregnancies", min_value=0.0, value=1.0, step=1.0)
            vals["Glucose"] = st.number_input("Glucose", min_value=0.0, value=120.0, step=1.0)
            vals["BloodPressure"] = st.number_input("Blood pressure", min_value=0.0, value=70.0, step=1.0)
            vals["SkinThickness"] = st.number_input("Skin thickness", min_value=0.0, value=20.0, step=1.0)
        with c2:
            vals["Insulin"] = st.number_input("Insulin", min_value=0.0, value=80.0, step=1.0)
            vals["BMI"] = st.number_input("BMI", min_value=0.0, value=25.0, step=0.1)
            vals["DiabetesPedigreeFunction"] = st.number_input(
                "Diabetes pedigree function", min_value=0.0, value=0.50, step=0.01
            )
            vals["Age"] = st.number_input("Age", min_value=1.0, value=30.0, step=1.0)

        submitted = st.form_submit_button("Run prediction", type="primary", use_container_width=True)

    if submitted:
        try:
            row = pd.DataFrame([{f: vals[f] for f in feature_names}])
            result, probs, labels, threshold = predict_rows(row)
            st.session_state.prediction_table = result
            st.session_state.prediction_probs = probs

            st.subheader("Prediction result")
            a, b = st.columns(2)
            a.metric("Model score", f"{probs[0] * 100:.1f}%")
            b.metric("Predicted class", "Class 1" if labels[0] == 1 else "Class 0")
            if labels[0] == 1:
                st.error("The model assigned this record to the positive class.")
            else:
                st.success("The model assigned this record to the negative class.")
            st.dataframe(result, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")


with bulk_tab:
    st.write("Upload a CSV with the eight feature columns. A `Diagnosis` column is not required.")
    st.download_button(
        "Download CSV template",
        data=pd.DataFrame(columns=feature_names).to_csv(index=False).encode("utf-8"),
        file_name="diabetes_input_template.csv",
        mime="text/csv",
    )
    upload = st.file_uploader("Choose CSV file", type=["csv"], key="bulk_file")
    if upload is not None:
        try:
            incoming = pd.read_csv(upload)
            missing = [f for f in feature_names if f not in incoming.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                incoming = incoming.loc[:, feature_names].copy()
                st.caption(f"{len(incoming)} records ready for prediction.")
                st.dataframe(incoming.head(10), use_container_width=True, hide_index=True)
                if st.button("Predict all records", type="primary"):
                    result, probs, labels, threshold = predict_rows(incoming)
                    st.session_state.prediction_table = result
                    st.session_state.prediction_probs = probs
                    st.success(f"Predictions completed for {len(result)} records.")
                    st.dataframe(result, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download prediction results",
                        data=result.to_csv(index=False).encode("utf-8"),
                        file_name="diabetes_prediction_results.csv",
                        mime="text/csv",
                    )
        except Exception as exc:
            st.error(f"Could not process the uploaded CSV: {exc}")


# =========================================================
# PREDICTION SUMMARY
# =========================================================
if st.session_state.prediction_table is not None:
    st.divider()
    st.header("Prediction summary")
    result = st.session_state.prediction_table
    probs = st.session_state.prediction_probs
    labels = result["Predicted_Class"].to_numpy()

    total = len(result)
    positive = int((labels == 1).sum())
    negative = int((labels == 0).sum())
    average_score = float(np.mean(probs) * 100)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Records processed", total)
    k2.metric("Positive class", positive)
    k3.metric("Negative class", negative)
    k4.metric("Average model score", f"{average_score:.1f}%")

    chart_a, chart_b = st.columns(2)
    with chart_a:
        st.subheader("Predicted class distribution")
        st.bar_chart(pd.Series(
            [negative, positive],
            index=["Class 0", "Class 1"],
            name="Records",
        ))
    with chart_b:
        st.subheader("Model score distribution")
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.hist(probs * 100, bins=10, edgecolor="white")
        ax.set_xlabel("Model score (%)")
        ax.set_ylabel("Number of records")
        ax.grid(axis="y", alpha=.2)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.subheader("Prediction records")
    st.dataframe(result, use_container_width=True, hide_index=True)
    st.download_button(
        "Export results as CSV",
        data=result.to_csv(index=False).encode("utf-8"),
        file_name="diabetes_prediction_results.csv",
        mime="text/csv",
    )
    st.caption(
        "Prediction summary counts describe submitted records. They are not "
        "accuracy or precision because the true labels for these new records are unknown."
    )


# =========================================================
# FOOTER
# =========================================================
st.divider()
st.caption(
    "GlucoSense · Multi-Layer Perceptron demonstration · "
    "Educational use only, not a clinical diagnostic tool."
)
