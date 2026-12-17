# Student Mark Prediction - Streamlit

## Folder structure

```text
student_mark_prediction_streamlit/
├── app.py
├── requirements.txt
└── models/
    └── best_regression_model.pkl
```

Copy your existing `best_regression_model.pkl` into `models/`.

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud deployment

1. Push `app.py`, `requirements.txt`, and the `models/` folder to one GitHub repository.
2. Make sure `models/best_regression_model.pkl` is committed and accessible.
3. In Streamlit Community Cloud, create an app from that repository.
4. Set the main file path to `app.py`.

## Important model notes

- The notebook trains with `G3` as the target.
- The notebook removes `G1`, `G2`, and `G3` from the input features. Therefore this app does not ask for G1 or G2.
- The notebook saves the complete preprocessing + regression pipeline as the pickle file.
- Pickled scikit-learn estimators are version-sensitive. The notebook's pickle emitted a scikit-learn 1.10.0 version warning when inspected in a different environment. Keep the deployment scikit-learn version aligned with the training environment. If loading fails, recreate and save the model in the deployment environment's scikit-learn version, then update this pin.
- Do not change the feature names or their meanings without retraining the model.
