# Diabetes Prediction using a Single-Layer Perceptron

An interactive machine learning project that demonstrates binary classification for diabetes prediction using a custom **Sigmoid Single-Layer Perceptron implemented from scratch with NumPy**. The project includes a Jupyter Notebook for data exploration, model training and evaluation, and a Streamlit dashboard for interactive prediction and model analysis.

> **Important:** This is an educational machine learning project, not a medical diagnostic tool. Its output must not be used to make healthcare decisions.

## Project overview

The goal of this project is to understand how a simple neural model can learn a binary classification task from numerical health-related measurements. The implementation makes the Perceptron's weights, bias, sigmoid activation, training updates and loss history explicit rather than using a ready-made classifier from scikit-learn.

The project provides two main experiences:

1. **Model development:** explore the dataset, split it into training and test sets, scale the features, train the custom Perceptron, evaluate it and save the trained model with its scaler.
2. **Interactive dashboard:** enter feature values, view an educational prediction, explore the dataset, adjust the classification threshold and inspect model evaluation charts.

## Main features

- Custom Sigmoid Single-Layer Perceptron implemented with NumPy.
- Dataset loading, inspection and data-quality checks using pandas.
- Stratified 80/20 train-test split.
- StandardScaler fitted on the training data only to reduce data leakage.
- Stochastic gradient-descent-style weight and bias updates.
- Binary cross-entropy training-loss tracking.
- Model evaluation using accuracy, precision, recall, F1-score, confusion matrix and ROC-AUC where available.
- Interactive Streamlit dashboard with:
  - Dataset overview and target distribution.
  - Patient measurement input form.
  - Educational prediction and sigmoid output score.
  - Adjustable classification threshold.
  - Model performance visualizations.
  - Confusion matrix and evaluation metric chart.
  - Training-loss and learned-weight visualizations.
  - Dataset explorer with feature distribution and scatter plots.

## Technology stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Perceptron calculations, sigmoid activation and parameter updates |
| pandas | Dataset loading and exploration |
| scikit-learn | Train-test splitting, feature scaling and evaluation metrics |
| Streamlit | Interactive web application |
| Plotly | Interactive dashboard charts |
| Matplotlib | Notebook visualizations |
| Seaborn | Notebook confusion-matrix visualization |
| Joblib | Saving and loading the trained model bundle |
| Jupyter Notebook | Model development and experimentation |

## Dataset

The project uses `data/Diabetes_prediction.csv`.

The dataset used in the project contains **1,000 records and 9 columns**: eight numerical input features and one binary target column named `Diagnosis`.

### Dataset columns

| Column | Description |
|---|---|
| `Pregnancies` | Number of pregnancies |
| `Glucose` | Plasma glucose concentration |
| `BloodPressure` | Diastolic blood pressure |
| `SkinThickness` | Triceps skin-fold thickness |
| `Insulin` | Two-hour serum insulin measurement |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Diabetes pedigree function score |
| `Age` | Age in years |
| `Diagnosis` | Target label: `0` or `1` |

### Target labels and distribution

- `0` — Non-diabetes class
- `1` — Diabetes class

The distribution observed during project exploration:

| Diagnosis | Records | Share |
|---|---:|---:|
| 0 | 694 | 69.4% |
| 1 | 306 | 30.6% |
| **Total** | **1,000** | **100%** |

The notebook checks missing values, duplicate rows, data types, target labels and selected unusual values before training. The dataset's original source and usage licence should be documented here if known. Do not assume a source or licence based only on column names.

## Model methodology

### 1. Feature and target separation

The eight input columns are used as features (`X`), while `Diagnosis` is the target (`y`).

### 2. Train-test split

The notebook uses a stratified split:

- Training set: 80%
- Test set: 20%
- `random_state=42`

Stratification helps preserve class proportions in both subsets.

### 3. Feature scaling

`StandardScaler` is fitted only on the training data. The fitted scaler then transforms both training and test data. The same scaler is saved and reused by the Streamlit app so user-entered values are transformed consistently.

### 4. Perceptron training

The custom model calculates a weighted sum plus bias and passes the result through a sigmoid activation function. It updates weights and bias during training and records binary cross-entropy loss after each epoch.

Notebook training configuration:

| Parameter | Value |
|---|---:|
| Learning rate | 0.01 |
| Number of epochs | 100 |
| Random state for initial weights | 42 |
| Default classification threshold | 0.50 |

### 5. Model evaluation

The notebook and dashboard use:

- **Accuracy:** proportion of all predictions that are correct.
- **Precision:** proportion of predicted positive cases that are actually positive.
- **Recall:** proportion of actual positive cases correctly identified.
- **F1-score:** harmonic mean of precision and recall.
- **Confusion matrix:** counts of true negatives, false positives, false negatives and true positives.
- **ROC-AUC:** evaluates ranking/discrimination from continuous model scores when both target classes are present.

A metric can be zero when the model predicts no positive cases at the selected threshold. This is a model-output/threshold behaviour, not necessarily a chart-rendering error. The threshold changes class decisions; it does not retrain or improve the underlying model. Review the confusion matrix and all metrics rather than relying on accuracy alone.

**Evaluation note:** the dashboard's interactive threshold slider recalculates metrics on the held-out test split for demonstration. For a rigorous final model-selection workflow, choose the threshold using validation data and report final performance once on an untouched test set.

## Project structure

```text
Diabetes-Prediction/
│
├── app.py
├── model.py
├── Diabetes_prediction.ipynb
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── Diabetes_prediction.csv
│
├── models/
│   └── diabetes_perceptron_model.pkl   # generated after training; not committed
│
└── output/
    └── exported charts and visualizations, if retained
```

Keep folder and file names consistent with the paths used in `app.py` and the notebook.

## Installation and setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository-name>.git
cd <your-repository-name>
```

Replace the placeholders with your actual GitHub username and repository name.

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## How to train the model

1. Confirm that `data/Diabetes_prediction.csv` exists.
2. Open `Diabetes_prediction.ipynb` in VS Code or Jupyter Notebook.
3. Make sure the notebook's working directory is the repository root, where `model.py` is located.
4. Run the notebook cells from top to bottom.
5. Review the dataset checks, training-loss chart, classification report and confusion matrix.
6. The final saving cell creates the `models` directory if necessary and saves the model bundle as:

```text
models/diabetes_perceptron_model.pkl
```

The saved bundle contains:
- The trained custom Perceptron.
- The fitted `StandardScaler`.
- The ordered feature names.
- The default classification threshold.

The saved model file is generated locally and is excluded from Git by `.gitignore`. If you clone the repository on another computer, retrain the model by running the notebook before launching the dashboard.

## How to run the Streamlit dashboard

After training has created the model bundle, run:

```bash
streamlit run app.py
```

Streamlit will print a local address in the terminal. Open that address in your browser.

If the app cannot find the model, check that the notebook has been executed successfully and that `models/diabetes_perceptron_model.pkl` exists. If the app cannot find the dataset, check the `data` folder and exact CSV filename.

## Understanding the classification threshold

The dashboard includes a classification-threshold slider. The Perceptron produces a sigmoid score between 0 and 1. The threshold converts that score into a class:

```python
prediction = int(score >= threshold)
```

For example, with a threshold of `0.50`, a score of `0.62` is assigned to class `1`. If the threshold is raised to `0.70`, that same score is assigned to class `0`.

A lower threshold generally produces more positive predictions and can increase recall while reducing precision. A higher threshold generally produces fewer positive predictions and can increase precision while reducing recall. The exact changes depend on the model's scores and test labels.

## Limitations

- A single-layer Perceptron is a simple baseline model and may not capture complex relationships in health data.
- Model performance depends on dataset quality, representativeness and the training procedure.
- The sigmoid score is not necessarily a calibrated clinical probability.
- Threshold changes alter classification decisions but do not improve the model's learned representation.
- The project has not been established as clinically validated or suitable for diagnosis.
- The dataset source and licence should be verified before redistribution or public use.

## Future improvements

- Compare the Perceptron with appropriate baseline classification models.
- Tune hyperparameters using a validation set or cross-validation.
- Select a threshold using validation data and a clearly stated objective.
- Add calibration and more detailed error analysis.
- Improve data provenance, documentation and reproducibility.
- Evaluate performance on an independent, representative dataset before any real-world application is considered.

## Author

**Created by:** Sreeram Ganesh S  
**Project:** Diabetes Prediction using a Single-Layer Perceptron  
**GitHub:** Add your GitHub profile or repository link.

## Disclaimer

This project is developed for educational and academic demonstration purposes only. It is not a medical device and must not be used to diagnose diabetes, rule out diabetes, or guide treatment. Users should consult qualified healthcare professionals for medical assessment.
