# Diabetes Prediction using Multi-Layer Perceptron

## Run locally

1. Keep the project structure:

```text
diabetes_multilayer_perceptron_model/
├── app.py
├── requirements.txt
├── data/
│   └── Diabetes_prediction.csv
└── models/
    └── diabetes_perceptron_model.pkl
```

2. Create and activate a virtual environment (recommended).
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Start the Streamlit app:

```bash
streamlit run app.py
```

## Important model notes

- The app uses the same `train_test_split` settings (`test_size=0.2`, `random_state=42`, `stratify=y`) to recreate the `StandardScaler` fitted in the notebook.
- The notebook currently saves the Keras model using `joblib`. This may be sensitive to TensorFlow/Keras version differences. For a more reliable deployment, save it in the native Keras format (`model.save("models/diabetes_model.keras")`) and load it with `tensorflow.keras.models.load_model`.
- This is an educational demonstration only, not a medical diagnostic tool. Do not use predictions for medical decisions.

## Model evaluation caution

The notebook's test-set classification report shows 65% accuracy, but the recall for class 1 (diabetes) is only 0.15. The model missed 52 of 61 positive cases in the test set. This is not adequate evidence of a useful screening model.
