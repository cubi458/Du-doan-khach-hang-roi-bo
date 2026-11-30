# Telecom Churn Model Demo

A Streamlit demo for the three trained classifiers in this project:

- `xgb_model.joblib` — XGBoost
- `rf_model.joblib` — Random Forest
- `lgb_model.joblib` — LightGBM

If `xgb_model.json` is present, the demo loads it instead of `xgb_model.joblib`. XGBoost's native JSON format is preferable when moving a model between environments.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The app supports entering one record or uploading a CSV for batch predictions. Choose one model or compare all available models. The CSV uploader accepts the original IBM Telco dataset: it selects the 20 features expected by the models, ignores extra columns such as churn labels, and converts text categories to the integer codes used by the models. Category codes are built in sorted order from the original training CSV in this project.

## Input encoding

The model files do not contain a separate preprocessing pipeline. The app uses the included training CSV to reproduce sorted category codes for raw CSV uploads. For the single-record form, enter model-ready numeric values. Prediction results show the classifier's stored class labels; check the original training labels before interpreting a class as “churn” or “no churn.”

If `xgb_model.joblib` cannot be loaded, open it in the environment where it was created and export the native Booster there:

```python
import joblib
from google.colab import files

classifier = joblib.load("xgb_model.joblib")
classifier.get_booster().save_model("xgb_model.json")
files.download("xgb_model.json")
```

Run this in Colab, download `xgb_model.json`, and place it beside `app.py`. The demo will load it automatically. The requirements pin scikit-learn and XGBoost to the versions used to train the models.
