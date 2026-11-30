# Telecom Churn Model Demo

A Streamlit demo for the trained churn models in this project. The single customer form supports the TabTransformer and bidirectional LSTM models in `TabTrans_LSTM/`, and displays the churn probability plus a Churn / Not churn decision using each model's saved threshold.

It also includes the three classic classifiers:

- `xgb_model.joblib` — XGBoost
- `rf_model.joblib` — Random Forest
- `lgb_model.joblib` — LightGBM

The fine-tuned BERT churn classifier is loaded from `churn_model/` (`config.json`, `model.pth`, and `preprocess.joblib`). It uses the raw input columns in `Logreg_n_SVM/model_metadata.json`, serializing each row as `Feature: value` text before tokenization.

If `xgb_model.json` is present, the demo loads it instead of `xgb_model.joblib`. XGBoost's native JSON format is preferable when moving a model between environments.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows with an NVIDIA CUDA GPU, install `requirements-gpu.txt` instead of the base requirements to use the CUDA-enabled PyTorch build. The BERT predictor automatically uses CUDA when available and falls back to CPU otherwise.

Single-record forms accept readable customer and service details for TabTransformer/BiLSTM, Logistic Regression/SVM, and BERT; these forms are hidden in CSV mode. The shared CSV workflow selects every loaded model by default, including XGBoost, Random Forest, LightGBM, TabTransformer, BiLSTM, Logistic Regression (SMOTE), SVM (RBF), and BERT Churn Classifier, with an option to choose a subset. Upload the original IBM Telco CSV with text categories or a model-ready CSV with ordinal category codes. Each model uses its own preprocessing, then returns a Churn / Not churn label and churn probability; combined predictions can be downloaded as one CSV. Large result tables show a preview while downloads keep every row.

## Input encoding

The classic model files do not contain a separate preprocessing pipeline, so the app rebuilds their category codes from the training CSV. The neural model folder includes its fitted preprocessing pipeline and saved decision thresholds. Logistic Regression/SVM use the fitted pipelines in `Logreg_n_SVM/` and derive their engineered features from the raw input columns. For future models, register required columns and a CSV batch-scoring callback in `build_model_registry` in `app.py`; the uploader, combined results, and download workflow are shared.

## Publish the web demo

Deploy this repository as a Streamlit app with `app.py` as the entry point. Include the `TabTrans_LSTM/`, `Logreg_n_SVM/`, `churn_model/`, and all model artifacts in the deployed project. Streamlit Cloud (or another Streamlit host) installs dependencies from `requirements.txt`.

After changing `requirements.txt`, push the updated file to the deployed branch and reboot/redeploy the app so the host rebuilds its Python environment. For local setup, run `python -m pip install -r requirements.txt` before starting Streamlit.

If `xgb_model.joblib` cannot be loaded, open it in the environment where it was created and export the native Booster there:

```python
import joblib
from google.colab import files

classifier = joblib.load("xgb_model.joblib")
classifier.get_booster().save_model("xgb_model.json")
files.download("xgb_model.json")
```

Run this in Colab, download `xgb_model.json`, and place it beside `app.py`. The demo will load it automatically. The requirements pin scikit-learn and XGBoost to the versions used to train the models.
