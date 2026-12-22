# Diabetes Prediction Using Multi-Layer Perceptron (MLP)

An educational machine learning project that uses a **Multi-Layer Perceptron (MLP)** neural network to classify diabetes status from selected health-related parameters. The project includes data exploration, preprocessing, model training and evaluation, and an interactive Streamlit dashboard for single and bulk predictions.

> **Disclaimer:** This project is developed for learning and demonstration purposes only. It is not a medical device and must not be used to diagnose diabetes or make healthcare decisions. Model outputs are not a substitute for professional medical advice or laboratory testing.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Machine Learning Approach](#machine-learning-approach)
- [Model Evaluation](#model-evaluation)
- [Streamlit Application](#streamlit-application)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Run the Jupyter Notebook](#run-the-jupyter-notebook)
- [Run the Streamlit Application](#run-the-streamlit-application)
- [Input Format](#input-format)
- [Generated Model Files](#generated-model-files)
- [Technologies Used](#technologies-used)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Project Overview

Diabetes is a health condition that requires appropriate medical assessment. This project demonstrates how machine learning can be applied to a binary classification problem using health-related data.

The model accepts eight input features and predicts one of two classes:

- **0:** Diabetes-negative class
- **1:** Diabetes-positive class

The project uses an MLP neural network built with TensorFlow/Keras. A Streamlit application provides an interface for entering an individual's feature values or uploading a CSV file for batch predictions.

The predictions are intended only to demonstrate the machine learning workflow. They do not establish whether a person has diabetes.

## Objectives

- Explore and understand the diabetes dataset.
- Clean invalid and missing data values.
- Prepare numerical features for machine learning.
- Train MLP neural network models.
- Compare model performance using classification metrics.
- Visualize model evaluation results.
- Save the trained model and preprocessing objects.
- Build an interactive Streamlit dashboard.
- Support both individual and CSV-based batch predictions.

## Dataset

**Dataset file:** `data/Diabetes_prediction.csv`

The dataset contains health-related numerical features and a target column named `Diagnosis`.

### Features

| Feature | Description |
|---|---|
| `Pregnancies` | Number of pregnancies |
| `Glucose` | Glucose measurement |
| `BloodPressure` | Blood pressure measurement |
| `SkinThickness` | Skin thickness measurement |
| `Insulin` | Insulin measurement |
| `BMI` | Body Mass Index |
| `DiabetesPedigreeFunction` | Diabetes pedigree function value |
| `Age` | Age of the individual |
| `Diagnosis` | Target class: 0 or 1 |

The eight columns above are used as input features. `Diagnosis` is the target variable and should not be included as an input when making predictions.

### Data preparation

The notebook includes data preparation steps such as:

1. Checking the dataset structure and data types.
2. Inspecting missing values and duplicate records.
3. Identifying invalid negative values in applicable health measurements.
4. Handling missing values with a median imputer.
5. Splitting the data into training, validation and test subsets.
6. Scaling numerical features using `StandardScaler`.

The imputer and scaler are fitted using training data to help prevent information leakage from the test set.

## Project Workflow

```text
Dataset
   |
   v
Data Loading and Exploration
   |
   v
Data Cleaning
   |
   v
Feature and Target Selection
   |
   v
Train / Validation / Test Split
   |
   v
Missing-Value Imputation
   |
   v
Feature Scaling
   |
   v
MLP Model Training
   |
   v
Model Evaluation and Comparison
   |
   v
Save Model and Preprocessing Objects
   |
   v
Streamlit Prediction Dashboard
   |
   +---- Single Prediction
   |
   +---- Bulk CSV Prediction
```

## Machine Learning Approach

### Multi-Layer Perceptron (MLP)

A Multi-Layer Perceptron is a feed-forward artificial neural network made up of an input layer, one or more hidden layers and an output layer.

In this project, the MLP learns patterns from the preprocessed health-related features and performs binary classification.

### Model development

The notebook trains and evaluates two MLP configurations. The architectures include dense layers, and the second configuration also uses dropout regularization. Early stopping and learning-rate adjustment are used in the training process where configured in the notebook.

The model development process includes:

- Splitting data before fitting preprocessing transformations.
- Imputing missing feature values.
- Standardizing numerical features.
- Calculating class weights to help address class imbalance.
- Training candidate MLP models.
- Comparing their evaluation results.
- Selecting and saving the best-performing model based on the notebook's evaluation process.

The actual model performance should be taken from the results produced when the notebook is run. No fixed accuracy or performance value is claimed in this README.

## Model Evaluation

The notebook evaluates the models using several classification metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual positive cases identified |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Measures the model's ability to distinguish between classes across thresholds |
| PR-AUC | Summarizes the precision-recall trade-off |

The notebook also generates visualizations such as:

- Confusion matrix
- ROC curve
- Precision-recall curve
- Model performance comparison
- Feature distribution plots
- Correlation heatmap

For an imbalanced classification problem, accuracy alone may not provide a complete picture. Precision, recall, F1-score and the confusion matrix should also be considered.

## Streamlit Application

The Streamlit dashboard provides an interactive interface for using the saved model.

### Main features

**1. Model information**
- Displays information about the loaded model and prediction workflow.

**2. Single prediction**
- Enter the eight required health-related feature values.
- Submit the values for prediction.
- View the predicted class and the model's output score.

**3. Bulk prediction**
- Upload a CSV file containing the required input columns.
- Generate predictions for multiple records.
- View a prediction summary and visualizations.

**4. Prediction summary**
- Displays a summary of the prediction results.
- Presents charts to help explore the output distribution.

The score shown by the application is a model output, not a clinically validated probability or medical risk assessment.

## Project Structure

The following is the recommended project layout:

```text
Diabetes-Prediction-MLP/
│
├── app.py
├── diabetes_multilayer_perceptron_model.ipynb
├── README.md
├── requirements.txt
│
├── data/
│   └── Diabetes_prediction.csv
│
└── models/
    ├── diabetes_mlp_model.keras
    ├── diabetes_imputer.joblib
    ├── diabetes_scaler.joblib
    └── model_metadata.json
```

If your notebook has a different filename, or if you use `app_polished.py` instead of `app.py`, update the filenames or rename the app file accordingly.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

Replace the repository URL with your GitHub repository URL.

### 2. Open the project folder

```bash
cd YOUR_REPOSITORY
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install the dependencies

If the repository contains `requirements.txt`, run:

```bash
pip install -r requirements.txt
```

If you do not have a requirements file yet, install the main packages with:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow streamlit joblib jupyter
```

## Run the Jupyter Notebook

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open the MLP notebook and run the cells in order.

The notebook performs data exploration, preprocessing, model training, evaluation and model saving. Run it successfully before launching the dashboard if the required model files are not already present.

## Run the Streamlit Application

Make sure the model and preprocessing files exist in the `models/` folder and that the dataset is available at the path expected by the application.

Run:

```bash
streamlit run app.py
```

Streamlit will display a local address in the terminal. Open that address in your browser to use the dashboard.

If your application file has another name, use that filename in the command. For example:

```bash
streamlit run app_polished.py
```

## Input Format

### Single prediction

Enter values for all eight input features:

```text
Pregnancies
Glucose
BloodPressure
SkinThickness
Insulin
BMI
DiabetesPedigreeFunction
Age
```

### Bulk prediction CSV

The uploaded CSV must contain these column names:

```csv
Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age
2,120,70,25,80,28.5,0.45,35
0,95,65,20,70,24.1,0.20,27
```

The values above are illustrative examples only, not medical recommendations or validated test cases.

For prediction, the CSV should contain the eight feature columns. The target column `Diagnosis` is not required.

## Generated Model Files

After the notebook completes its model-saving section, the following files are expected:

| File | Purpose |
|---|---|
| `diabetes_mlp_model.keras` | Trained MLP neural network |
| `diabetes_imputer.joblib` | Fitted missing-value imputer |
| `diabetes_scaler.joblib` | Fitted feature scaler |
| `model_metadata.json` | Model metadata, feature names and related settings |

Keep these files together in the `models/` directory. The Streamlit app depends on the saved model and preprocessing objects.

Do not use preprocessing objects from a different model-training run unless they were fitted with the same feature order and compatible training pipeline.

## Technologies Used

- **Python**: Main programming language
- **Jupyter Notebook**: Data analysis and model development
- **Pandas**: Data loading and manipulation
- **NumPy**: Numerical operations
- **Matplotlib**: Data and model visualizations
- **Seaborn**: Exploratory data analysis visualizations
- **Scikit-learn**: Data preprocessing, splitting and evaluation metrics
- **TensorFlow / Keras**: MLP neural network development
- **Joblib**: Saving preprocessing objects
- **Streamlit**: Interactive prediction dashboard
- **Git and GitHub**: Version control and project hosting

## Limitations

- The model's performance depends on the quality, size and representativeness of the dataset.
- A prediction can be incorrect, including for people whose health status is not represented well in the training data.
- Dataset-based evaluation does not establish clinical reliability.
- The model has not been presented as clinically validated.
- The output must not be used to start, stop or change medication, or to make healthcare decisions.
- A qualified healthcare professional and appropriate medical testing are necessary for real-world assessment.

## Future Improvements

- Evaluate the model on larger and more diverse datasets.
- Improve handling of class imbalance and compare additional classification algorithms.
- Add model explainability methods to understand feature contributions.
- Add automated validation for uploaded CSV files.
- Improve model monitoring and experiment tracking.
- Evaluate generalization using suitable external data.
- Conduct appropriate clinical validation before considering any real-world healthcare use.

## Author

**Sreeram Ganesh S**

B.Tech Information Technology  
Saranathan College of Engineering

- GitHub: https://github.com/sreeramganesh

---

If you find this project useful for learning, feel free to explore the code and suggest improvements.
