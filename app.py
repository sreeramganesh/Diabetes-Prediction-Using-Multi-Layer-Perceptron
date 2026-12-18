import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------
# Mall Customer Segmentation | Streamlit Application
# ---------------------------------------------------------
st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_kmeans_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
DATA_PATH = BASE_DIR / "data" / "Mall_Customers.csv"

FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
DISPLAY_NAMES = {
    "Age": "Age",
    "Annual Income (k$)": "Annual Income (k$)",
    "Spending Score (1-100)": "Spending Score (1-100)"
}

@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"Scaler file not found: {SCALER_PATH}")
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)

@st.cache_data
def load_default_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None

def segment_label(cluster_id):
    # Descriptive labels are based on the typical five-cluster
    # Mall Customers pattern. The numeric cluster ID remains authoritative.
    labels = {
        0: "Low Income, Low Spending",
        1: "Young, Moderate Income, Higher Spending",
        2: "High Income, High Spending",
        3: "High Income, Low Spending",
        4: "Older, Moderate Income, Moderate Spending"
    }
    return labels.get(int(cluster_id), f"Cluster {cluster_id}")

def validate_customer_data(df):
    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        return False, f"Missing required feature columns: {', '.join(missing)}"
    try:
        df[FEATURES].astype(float)
    except (ValueError, TypeError):
        return False, "The three model features must contain numeric values."
    if df[FEATURES].isna().any().any():
        return False, "The model feature columns contain missing values. Please clean them first."
    return True, ""

def predict_clusters(df, model, scaler):
    feature_frame = df[FEATURES].astype(float)
    scaled = scaler.transform(feature_frame)
    return model.predict(scaled)

def make_scatter(data, x, y, title):
    fig, ax = plt.subplots(figsize=(9, 5))
    scatter = ax.scatter(
        data[x], data[y], c=data["Cluster"],
        cmap="tab10", s=65, alpha=0.8, edgecolors="white", linewidths=0.4
    )
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title)
    ax.grid(alpha=0.2)
    legend = ax.legend(*scatter.legend_elements(), title="Cluster", loc="best")
    ax.add_artist(legend)
    fig.tight_layout()
    return fig

# Sidebar
st.sidebar.title("🛍️ Mall Segmentation")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Customer Segmentation", "Explore Dataset", "About the Model"]
)
st.sidebar.markdown("---")
st.sidebar.caption("K-Means clustering | 5 customer segments")

st.title("🛍️ Mall Customer Segmentation")
st.caption("Understand customer groups using Age, Annual Income and Spending Score.")

try:
    model, scaler = load_artifacts()
except Exception as exc:
    st.error(f"Unable to load the trained model or scaler. {exc}")
    st.info(
        "Keep the files in this structure: "
        "`app.py`, `models/best_kmeans_model.pkl`, and `models/scaler.pkl`."
    )
    st.stop()

default_data = load_default_data()

# Overview
if page == "Overview":
    st.subheader("Project Overview")
    st.write(
        "This application uses the saved K-Means model to group mall customers "
        "into five clusters. It uses the same three numerical features used "
        "during model training."
    )

    if default_data is not None:
        ok, message = validate_customer_data(default_data)
        if ok:
            overview_data = default_data.copy()
            overview_data["Cluster"] = predict_clusters(overview_data, model, scaler)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Customers", f"{len(overview_data):,}")
            c2.metric("Number of Clusters", model.n_clusters)
            c3.metric("Average Age", f"{overview_data['Age'].mean():.1f}")
            c4.metric("Average Spending Score", f"{overview_data['Spending Score (1-100)'].mean():.1f}")

            st.markdown("### Customer segments")
            counts = overview_data["Cluster"].value_counts().sort_index()
            col1, col2 = st.columns([1, 1])
            with col1:
                st.dataframe(
                    pd.DataFrame({
                        "Cluster": counts.index,
                        "Segment": [segment_label(i) for i in counts.index],
                        "Customers": counts.values,
                        "Share (%)": (counts.values / len(overview_data) * 100).round(1)
                    }),
                    use_container_width=True,
                    hide_index=True
                )
            with col2:
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.pie(counts.values, labels=[f"Cluster {i}" for i in counts.index],
                       autopct="%1.1f%%", startangle=90)
                ax.set_title("Customer distribution")
                st.pyplot(fig)
                plt.close(fig)

            st.markdown("### Income vs Spending Score")
            st.pyplot(make_scatter(
                overview_data, "Annual Income (k$)",
                "Spending Score (1-100)", "Customer segments"
            ))
        else:
            st.warning(message)
    else:
        st.warning("Default dataset was not found at `data/Mall_Customers.csv`.")
        st.write("You can still use the Customer Segmentation page to predict a customer or upload a CSV.")

# Customer segmentation
elif page == "Customer Segmentation":
    st.subheader("Predict a Customer Segment")
    st.write("Enter a customer's details. The trained scaler and K-Means model will assign a cluster.")

    left, right = st.columns([1, 1])
    with left:
        age = st.number_input("Age", min_value=1, max_value=100, value=30, step=1)
        income = st.number_input("Annual Income (k$)", min_value=0.0, max_value=300.0,
                                 value=60.0, step=1.0)
        spending = st.slider("Spending Score (1-100)", min_value=1, max_value=100, value=50)

        if st.button("Predict Customer Segment", type="primary", use_container_width=True):
            input_df = pd.DataFrame([{
                "Age": age,
                "Annual Income (k$)": income,
                "Spending Score (1-100)": spending
            }])
            cluster = int(predict_clusters(input_df, model, scaler)[0])
            st.session_state["last_prediction"] = {
                "cluster": cluster, "age": age,
                "income": income, "spending": spending
            }

    with right:
        st.markdown("#### Prediction result")
        result = st.session_state.get("last_prediction")
        if result:
            st.success(f"Assigned to Cluster {result['cluster']}")
            st.subheader(segment_label(result["cluster"]))
            st.write(f"**Age:** {result['age']}")
            st.write(f"**Annual income:** {result['income']:.1f} k$")
            st.write(f"**Spending score:** {result['spending']}")
            st.caption("The segment label is a descriptive interpretation; the model output is the cluster number.")
        else:
            st.info("Enter the customer details and click **Predict Customer Segment**.")

    st.markdown("---")
    st.subheader("Predict segments for a CSV file")
    st.write(f"Upload a CSV containing these columns: `{', '.join(FEATURES)}`.")
    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
    if uploaded is not None:
        try:
            upload_df = pd.read_csv(uploaded)
            ok, message = validate_customer_data(upload_df)
            if not ok:
                st.error(message)
            else:
                result_df = upload_df.copy()
                result_df["Cluster"] = predict_clusters(result_df, model, scaler)
                result_df["Segment"] = result_df["Cluster"].map(segment_label)
                st.success(f"Predicted clusters for {len(result_df)} customers.")
                st.dataframe(result_df, use_container_width=True)
                st.download_button(
                    "Download predictions as CSV",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="mall_customer_segment_predictions.csv",
                    mime="text/csv"
                )
        except Exception as exc:
            st.error(f"Could not process the uploaded file: {exc}")

# Explore dataset
elif page == "Explore Dataset":
    st.subheader("Explore Customer Dataset")
    if default_data is None:
        st.warning("Dataset not found. Place `Mall_Customers.csv` inside the `data` folder.")
    else:
        df = default_data.copy()
        ok, message = validate_customer_data(df)
        if not ok:
            st.error(message)
        else:
            df["Cluster"] = predict_clusters(df, model, scaler)
            st.markdown("### Dataset preview")
            st.dataframe(df, use_container_width=True)
            st.markdown("### Cluster profiles")
            profile = df.groupby("Cluster").agg(
                Customer_Count=("Cluster", "size"),
                Average_Age=("Age", "mean"),
                Average_Income=("Annual Income (k$)", "mean"),
                Average_Spending=("Spending Score (1-100)", "mean")
            ).round(2)
            profile["Segment"] = [segment_label(i) for i in profile.index]
            st.dataframe(profile, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                st.pyplot(make_scatter(
                    df, "Annual Income (k$)", "Spending Score (1-100)",
                    "Annual Income vs Spending Score"
                ))
                plt.close("all")
            with col2:
                st.pyplot(make_scatter(
                    df, "Age", "Spending Score (1-100)",
                    "Age vs Spending Score"
                ))
                plt.close("all")

            st.download_button(
                "Download dataset with cluster labels",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="mall_customers_with_clusters.csv",
                mime="text/csv"
            )

# About
elif page == "About the Model":
    st.subheader("Model Information")
    st.markdown("""
    **Algorithm:** K-Means clustering  
    **Number of clusters:** 5  
    **Initialization:** k-means++  
    **Random state:** 42  
    **Number of initializations:** 10  

    **Features used for prediction**
    1. Age
    2. Annual Income (k$)
    3. Spending Score (1-100)

    The input values are transformed using the saved `StandardScaler` before
    being passed to the saved K-Means model. This is important because the
    model was trained on scaled features.
    """)
    st.markdown("### Important notes")
    st.info(
        "CustomerID and Gender are not used by this saved model. "
        "Do not add them to the model input feature matrix. "
        "The model predicts cluster IDs, not supervised customer categories."
    )
    st.markdown("### Required project structure")
    st.code(
        "project/\n"
        "├── app.py\n"
        "├── data/\n"
        "│   └── Mall_Customers.csv\n"
        "└── models/\n"
        "    ├── best_kmeans_model.pkl\n"
        "    └── scaler.pkl",
        language="text"
    )

st.markdown("---")
st.caption("Mall Customer Segmentation | K-Means Clustering Project")
