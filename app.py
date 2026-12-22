from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# Import the class BEFORE joblib.load(). This is required to restore the
# saved custom perceptron object from the pickle file.
from model import sigmoidperceptron  # noqa: F401


# ============================================================
# PAGE SETUP
# ============================================================
st.set_page_config(
    page_title="Diabetes Intelligence | Perceptron Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "diabetes_perceptron_model.pkl"
DATA_PATH = BASE_DIR / "data" / "Diabetes_prediction.csv"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

FIELD_CONFIG = {
    "Pregnancies": ("Pregnancies", "Number of times pregnant", 0, 30, 0, 1),
    "Glucose": ("Glucose (mg/dL)", "Plasma glucose concentration", 0.0, 500.0, 120.0, 1.0),
    "BloodPressure": ("Blood pressure (mm Hg)", "Diastolic blood pressure", 0.0, 250.0, 70.0, 1.0),
    "SkinThickness": ("Skin thickness (mm)", "Triceps skin-fold thickness", 0.0, 150.0, 20.0, 1.0),
    "Insulin": ("Insulin (mu U/ml)", "2-hour serum insulin", 0.0, 3000.0, 80.0, 1.0),
    "BMI": ("BMI (kg/m²)", "Body mass index", 0.0, 100.0, 25.0, 0.1),
    "DiabetesPedigreeFunction": ("Diabetes pedigree function", "Pedigree function score", 0.0, 5.0, 0.5, 0.01),
    "Age": ("Age (years)", "Age in years", 1, 120, 30, 1),
}

st.markdown(
    """
    <style>
    .block-container {max-width: 1480px; padding-top: 1.7rem; padding-bottom: 3rem;}
    .hero {
        padding: 1.65rem 1.8rem; border-radius: 20px; margin-bottom: 1rem;
        background: linear-gradient(120deg, #17365f 0%, #26345f 55%, #352b62 100%);
        border: 1px solid rgba(150,180,230,.25);
    }
    .hero h1 {color: #fff; font-size: 2.25rem; margin: 0;}
    .hero p {color: #dce8fa; margin: .45rem 0 0 0; font-size: 1rem;}
    .subtle {color: #9eacc0; font-size: .9rem;}
    div[data-testid="stMetric"] {
        background: rgba(120,145,180,.09);
        border: 1px solid rgba(145,165,195,.2);
        border-radius: 14px; padding: 13px 15px;
    }
    .result-card {
        border-radius: 16px; padding: 1.1rem 1.25rem;
        border: 1px solid rgba(150,170,200,.24);
        min-height: 130px;
    }
    .positive {background: rgba(190,55,70,.13);}
    .negative {background: rgba(35,150,105,.13);}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD MODEL AND DATASET
# ============================================================
@st.cache_resource
def load_model_bundle(path_text):
    path = Path(path_text)
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {path}. Run the notebook training and saving cells."
        )

    bundle = joblib.load(path)
    required_keys = {"model", "scaler", "feature_names", "threshold"}

    if not isinstance(bundle, dict):
        raise TypeError("The saved model file must contain a dictionary bundle.")

    missing = required_keys.difference(bundle.keys())
    if missing:
        raise ValueError("Model bundle is missing: " + ", ".join(sorted(missing)))

    if not isinstance(bundle["model"], sigmoidperceptron):
        raise TypeError(
            "The saved model was not created with the current model.py class. "
            "Replace model.py, retrain the notebook, and save the model again."
        )

    return bundle


@st.cache_data
def load_dataset(path_text):
    path = Path(path_text)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)
    required_columns = set(FEATURES + ["Diagnosis"])
    missing = required_columns.difference(data.columns)

    if missing:
        raise ValueError("Dataset is missing columns: " + ", ".join(sorted(missing)))

    return data


try:
    bundle = load_model_bundle(str(MODEL_PATH))
    dataset = load_dataset(str(DATA_PATH))
except Exception as error:
    st.error(f"Application setup error: {error}")
    st.info(
        "Check that app.py, model.py, the data folder and the models folder "
        "are all inside the same project directory."
    )
    st.stop()

model = bundle["model"]
scaler = bundle["scaler"]
saved_feature_names = list(bundle["feature_names"])
saved_threshold = float(bundle["threshold"])

if saved_feature_names != FEATURES:
    st.error(
        "The feature order saved with the model does not match the dashboard. "
        f"Saved order: {saved_feature_names}"
    )
    st.stop()

if dataset[FEATURES + ["Diagnosis"]].isna().any().any():
    st.error("The dataset contains missing values. Resolve them before evaluation.")
    st.stop()


# ============================================================
# RECREATE THE HELD-OUT TEST SPLIT FOR EVALUATION
# IMPORTANT: Do not cache the scaler/model arguments. They are
# Python objects that Streamlit may be unable to hash.
# ============================================================
def evaluate_holdout(dataframe, fitted_scaler, fitted_model, threshold):
    X = dataframe[FEATURES].to_numpy(dtype=float)
    y = dataframe["Diagnosis"].to_numpy(dtype=int)

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Diagnosis must contain only binary labels 0 and 1.")

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    X_test_scaled = fitted_scaler.transform(X_test)
    scores = fitted_model.predict_proba(X_test_scaled)
    predictions = (scores >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }

    try:
        metrics["roc_auc"] = roc_auc_score(y_test, scores)
    except ValueError:
        metrics["roc_auc"] = float("nan")

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    return y_test, scores, predictions, metrics, matrix


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## 🩺 Diabetes Intelligence")
    st.caption("Single-Layer Perceptron dashboard")
    st.divider()

    threshold = st.slider(
        "Classification threshold",
        min_value=0.10,
        max_value=0.90,
        value=float(np.clip(saved_threshold, 0.10, 0.90)),
        step=0.05,
        help="Scores equal to or above this threshold are classified as class 1.",
    )

    st.divider()
    st.markdown("**Model information**")
    st.caption("Algorithm: Custom NumPy Single-Layer Perceptron")
    st.caption("Evaluation: Stratified 80/20 hold-out split")
    st.caption("Target: Diagnosis (0 or 1)")


# ============================================================
# EVALUATE CURRENT THRESHOLD
# ============================================================
try:
    y_test, test_scores, test_predictions, metrics, cm = evaluate_holdout(
        dataset, scaler, model, threshold
    )
except Exception as error:
    st.error(f"Could not evaluate the saved model: {error}")
    st.stop()


# ============================================================
# HEADER AND KPI CARDS
# ============================================================
st.markdown(
    """
    <div class="hero">
      <h1>🩺 Diabetes Prediction Dashboard</h1>
      <p>Explore dataset patterns, inspect model performance, and generate an educational prediction.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Educational demonstration only. This model is not a medical diagnostic tool "
    "and must not be used to make healthcare decisions."
)

kpi_cols = st.columns(4)
kpi_cols[0].metric("Test accuracy", f"{metrics['accuracy']:.1%}")
kpi_cols[1].metric("Precision", f"{metrics['precision']:.1%}")
kpi_cols[2].metric("Recall", f"{metrics['recall']:.1%}")
kpi_cols[3].metric("F1-score", f"{metrics['f1']:.1%}")

tabs = st.tabs(
    ["📊 Overview", "🧪 Predict", "📈 Model Performance", "🗂️ Dataset Explorer"]
)


# ============================================================
# TAB 1: OVERVIEW
# ============================================================
with tabs[0]:
    st.subheader("Dashboard overview")
    overview_cols = st.columns(3)
    overview_cols[0].metric("Dataset records", f"{len(dataset):,}")
    overview_cols[1].metric("Input features", len(FEATURES))
    overview_cols[2].metric("Test records", len(y_test))

    left, right = st.columns(2)

    with left:
        target_counts = (
            dataset["Diagnosis"]
            .map({0: "Non-Diabetes (0)", 1: "Diabetes (1)"})
            .value_counts()
            .rename_axis("Class")
            .reset_index(name="Records")
        )
        fig_target = px.bar(
            target_counts,
            x="Class",
            y="Records",
            color="Class",
            text="Records",
            title="Target class distribution",
            template="plotly_dark",
        )
        fig_target.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig_target, use_container_width=True)

    with right:
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted 0", "Predicted 1"],
                y=["Actual 0", "Actual 1"],
                colorscale="Blues",
                text=cm,
                texttemplate="%{text}",
                hovertemplate="Actual: %{y}<br>%{x}<br>Count: %{z}<extra></extra>",
            )
        )
        fig_cm.update_layout(
            title="Confusion matrix",
            xaxis_title="Predicted class",
            yaxis_title="Actual class",
            template="plotly_dark",
            height=360,
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("#### Confusion matrix guide")
    st.write(
        "**True Negative:** actual 0, predicted 0 · "
        "**False Positive:** actual 0, predicted 1 · "
        "**False Negative:** actual 1, predicted 0 · "
        "**True Positive:** actual 1, predicted 1"
    )


# ============================================================
# TAB 2: PREDICTION FORM
# ============================================================
with tabs[1]:
    st.subheader("Patient measurements")
    st.markdown(
        '<p class="subtle">Enter values using the units shown beside each field.</p>',
        unsafe_allow_html=True,
    )

    with st.form("patient_prediction_form"):
        left, right = st.columns(2)
        values = {}

        for index, feature in enumerate(FEATURES):
            label, help_text, minimum, maximum, default, step = FIELD_CONFIG[feature]
            column = left if index % 2 == 0 else right

            with column:
                if feature in {"Pregnancies", "Age"}:
                    value = st.number_input(
                        label,
                        min_value=int(minimum),
                        max_value=int(maximum),
                        value=int(default),
                        step=int(step),
                        help=help_text,
                    )
                else:
                    value = st.number_input(
                        label,
                        min_value=float(minimum),
                        max_value=float(maximum),
                        value=float(default),
                        step=float(step),
                        help=help_text,
                    )
                values[feature] = value

        submitted = st.form_submit_button(
            "✨ Generate prediction",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        input_frame = pd.DataFrame(
            [[values[name] for name in saved_feature_names]],
            columns=saved_feature_names,
        )
        scaled_input = scaler.transform(input_frame)
        score = float(model.predict(scaled_input[0]))
        predicted_class = int(score >= threshold)

        st.divider()
        st.subheader("Prediction result")
        result_col, score_col = st.columns([1.25, 1])

        with result_col:
            if predicted_class == 1:
                st.markdown(
                    """
                    <div class="result-card positive">
                      <h3>Class 1 · Diabetes</h3>
                      <p>The model classified the entered measurements as class 1.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="result-card negative">
                      <h3>Class 0 · Non-Diabetes</h3>
                      <p>The model classified the entered measurements as class 0.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with score_col:
            st.metric("Sigmoid model score", f"{score:.4f}")
            st.progress(float(np.clip(score, 0.0, 1.0)))
            st.caption(
                f"Decision threshold: {threshold:.2f}. "
                "This score is not a medically calibrated probability."
            )

        with st.expander("Review entered measurements"):
            st.dataframe(input_frame, use_container_width=True, hide_index=True)

        st.warning(
            "This educational prediction cannot diagnose diabetes or rule it out. "
            "Consult a qualified healthcare professional for medical assessment."
        )


# ============================================================
# TAB 3: MODEL PERFORMANCE
# ============================================================
with tabs[2]:
    st.subheader("Model performance")
    st.caption(
        "Metrics are calculated on the held-out test split using the selected threshold."
    )

    matrix_col, metric_col = st.columns(2)

    with matrix_col:
        fig_matrix = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted 0", "Predicted 1"],
                y=["Actual 0", "Actual 1"],
                colorscale="Blues",
                text=cm,
                texttemplate="%{text}",
                hovertemplate="Actual: %{y}<br>%{x}<br>Count: %{z}<extra></extra>",
            )
        )
        fig_matrix.update_layout(
            title="Confusion matrix",
            xaxis_title="Predicted label",
            yaxis_title="Actual label",
            template="plotly_dark",
            height=390,
        )
        st.plotly_chart(fig_matrix, use_container_width=True)

    with metric_col:
        metric_frame = pd.DataFrame(
            {
                "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
                "Score": [
                    metrics["accuracy"],
                    metrics["precision"],
                    metrics["recall"],
                    metrics["f1"],
                ],
            }
        )
        fig_metrics = px.bar(
            metric_frame,
            x="Metric",
            y="Score",
            color="Metric",
            text=metric_frame["Score"].map(lambda value: f"{value:.1%}"),
            title="Evaluation metrics",
            template="plotly_dark",
        )
        fig_metrics.update_traces(textposition="outside", cliponaxis=False)
        fig_metrics.update_yaxes(range=[0, 1.12], tickformat=".0%")
        fig_metrics.update_layout(
            showlegend=False,
            height=390,
            margin=dict(t=65, b=25),
        )
        st.plotly_chart(fig_metrics, use_container_width=True)

    st.markdown("### Metric values")
    metric_cards = st.columns(4)
    metric_cards[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
    metric_cards[1].metric("Precision", f"{metrics['precision']:.1%}")
    metric_cards[2].metric("Recall", f"{metrics['recall']:.1%}")
    metric_cards[3].metric("F1-score", f"{metrics['f1']:.1%}")

    st.markdown("### Training loss")
    loss_history = getattr(model, "loss_history", [])
    if len(loss_history) > 0:
        loss_df = pd.DataFrame(
            {
                "Epoch": np.arange(1, len(loss_history) + 1),
                "Binary cross-entropy loss": loss_history,
            }
        )
        fig_loss = px.line(
            loss_df,
            x="Epoch",
            y="Binary cross-entropy loss",
            markers=True,
            title="Training loss across epochs",
            template="plotly_dark",
        )
        fig_loss.update_layout(height=330)
        st.plotly_chart(fig_loss, use_container_width=True)
    else:
        st.info("Training-loss history was not found in the saved model.")

    st.markdown("### Learned perceptron weights")
    weight_values = np.asarray(model.weight, dtype=float)
    weight_df = pd.DataFrame(
        {"Feature": saved_feature_names, "Weight": weight_values}
    ).sort_values("Weight")

    fig_weights = px.bar(
        weight_df,
        x="Weight",
        y="Feature",
        orientation="h",
        color="Weight",
        color_continuous_scale="RdBu",
        title="Learned weights by feature",
        template="plotly_dark",
    )
    fig_weights.update_layout(height=420)
    st.plotly_chart(fig_weights, use_container_width=True)
    st.caption(
        "Weights describe the learned coefficients after feature scaling. "
        "They are not causal explanations or clinical feature importance."
    )

    tn, fp, fn, tp = cm.ravel()
    with st.expander("Confusion matrix counts"):
        count_df = pd.DataFrame(
            {
                "Measure": [
                    "True Negative",
                    "False Positive",
                    "False Negative",
                    "True Positive",
                ],
                "Count": [tn, fp, fn, tp],
            }
        )
        st.dataframe(count_df, use_container_width=True, hide_index=True)

    if metrics["recall"] == 0:
        st.error(
            "Recall is currently zero: the model did not identify any positive "
            "class records at this threshold. This is a model-performance issue, "
            "not a graph-rendering issue. Retrain and validate the model before "
            "interpreting its predictions."
        )


# ============================================================
# TAB 4: DATASET EXPLORER
# ============================================================
with tabs[3]:
    st.subheader("Dataset explorer")

    d1, d2, d3 = st.columns(3)
    d1.metric("Rows", f"{len(dataset):,}")
    d2.metric("Columns", len(dataset.columns))
    d3.metric("Duplicate rows", int(dataset.duplicated().sum()))

    left, right = st.columns(2)

    with left:
        selected_feature = st.selectbox(
            "Select a feature",
            FEATURES,
            index=1,
        )
        fig_hist = px.histogram(
            dataset,
            x=selected_feature,
            color="Diagnosis",
            barmode="overlay",
            opacity=0.7,
            nbins=30,
            title=f"Distribution of {selected_feature}",
            template="plotly_dark",
        )
        fig_hist.update_layout(height=370)
        st.plotly_chart(fig_hist, use_container_width=True)

    with right:
        x_feature = st.selectbox(
            "X-axis",
            FEATURES,
            index=1,
            key="scatter_x_feature",
        )
        y_feature = st.selectbox(
            "Y-axis",
            FEATURES,
            index=5,
            key="scatter_y_feature",
        )
        fig_scatter = px.scatter(
            dataset,
            x=x_feature,
            y=y_feature,
            color="Diagnosis",
            opacity=0.7,
            title=f"{x_feature} vs {y_feature}",
            template="plotly_dark",
        )
        fig_scatter.update_layout(height=370)
        st.plotly_chart(fig_scatter, use_container_width=True)

    with st.expander("View dataset"):
        st.dataframe(dataset, use_container_width=True, hide_index=True)

    with st.expander("Data quality summary"):
        quality = pd.DataFrame(
            {
                "Missing values": dataset.isna().sum(),
                "Unique values": dataset.nunique(),
                "Data type": dataset.dtypes.astype(str),
            }
        )
        st.dataframe(quality, use_container_width=True)

        if (dataset["Age"] < 0).any():
            st.warning(
                "Negative Age values were found. Investigate these records in the "
                "source dataset before drawing conclusions."
            )


# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption(
    "Diabetes Prediction Dashboard · Custom NumPy Single-Layer Perceptron · "
    "Educational use only"
)
