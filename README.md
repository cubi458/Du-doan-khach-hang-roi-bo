# Telecom Churn Model Demo

A Streamlit demo for the trained churn models in this project. The single customer form supports the TabTransformer and bidirectional LSTM models in `TabTrans_LSTM/`, and displays the churn probability plus a Churn / Not churn decision using each model's saved threshold.

It also includes the three classic classifiers:

- `xgb_model.joblib` — XGBoost
- `rf_model.joblib` — Random Forest
- `lgb_model.joblib` — LightGBM

If `xgb_model.json` is present, the demo loads it instead of `xgb_model.joblib`. XGBoost's native JSON format is preferable when moving a model between environments.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The deep learning form accepts customer and service details as readable category choices and numeric charges/tenure. It uses the shared fitted preprocessor stored in `TabTrans_LSTM/shared_preprocessor.joblib`. Classic models support entering model-ready numeric values or uploading a CSV for batch predictions. The CSV uploader accepts the original IBM Telco dataset and converts text categories to the integer codes used by those models.

## Input encoding

The classic model files do not contain a separate preprocessing pipeline. The neural model folder includes its fitted preprocessing pipeline and saved classification thresholds. The app maps class 1 to Churn and class 0 to Not churn, matching the model training labels.

## Publish the web demo

Deploy this repository as a Streamlit app with `app.py` as the entry point. Include the `TabTrans_LSTM/` folder and all model artifacts in the deployed project. Streamlit Cloud (or another Streamlit host) installs dependencies from `requirements.txt`.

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
