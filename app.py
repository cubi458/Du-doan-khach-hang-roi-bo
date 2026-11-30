from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from deep_learning import (
    CAT_COLUMNS,
    NUM_COLUMNS,
    load_neural_bundle,
    predict_churn,
    predict_churn_batch,
)
from churn_text_model import load_churn_text_bundle, predict_churn_text_batch


ROOT = Path(__file__).resolve().parent
MODEL_FILES = {
    "XGBoost": ROOT / "xgb_model.joblib",
    "Random Forest": ROOT / "rf_model.joblib",
    "LightGBM": ROOT / "lgb_model.joblib",
}
XGBOOST_JSON = ROOT / "xgb_model.json"
TRAIN_DATA_PATH = ROOT / "IBM_Telco_customer_churn_IBM_dataset.csv"
LOGREG_SVM_ROOT = ROOT / "Logreg_n_SVM"
LOGREG_SVM_FILES = {
    "Logistic Regression (SMOTE)": LOGREG_SVM_ROOT / "logreg_churn_pipeline.joblib",
    "SVM (RBF) + class_weight": LOGREG_SVM_ROOT / "svm_churn_pipeline.joblib",
}
LOGREG_SVM_METADATA = LOGREG_SVM_ROOT / "model_metadata.json"
NUMERIC_FEATURES = {"tenure_months", "monthly_charges", "total_charges"}

# Used only if a model does not expose its training column names.
KNOWN_FEATURES = [
    "City", "Gender", "Senior_Citizen", "Partner", "Dependents",
    "Tenure_Months", "Phone_Service", "Multiple_Lines", "Internet_Service",
    "Online_Security", "Online_Backup", "Device_Protection", "Tech_Support",
    "Streaming_TV", "Streaming_Movies", "Contract", "Paperless_Billing",
    "Payment_Method", "Monthly_Charges", "Total_Charges",
]

VI_TRANSLATIONS = {
    "Machine learning · interactive demo": "Học máy · bản demo tương tác",
    "Telecom churn lab": "Dự đoán khách hàng rời mạng",
    "Run predictions with the trained XGBoost, Random Forest, and LightGBM models. Try a sample record or score a CSV.": "Dự đoán bằng các mô hình XGBoost, Random Forest và LightGBM đã huấn luyện. Nhập một bản ghi hoặc tải CSV để dự đoán.",
    "Model loading details": "Chi tiết tải mô hình",
    "Could not load model:": "Không tải được mô hình:",
    "No model could be loaded. Install the packages in `requirements.txt` and keep the three `.joblib` files beside `app.py`.": "Không tải được mô hình nào. Hãy cài các thư viện trong `requirements.txt` và đặt các file mô hình cạnh `app.py`.",
    "features": "đặc trưng",
    "Classes": "Các lớp",
    "available after prediction": "sẽ hiện sau khi dự đoán",
    "Unavailable": "Chưa khả dụng",
    "Run a prediction": "Thực hiện dự đoán",
    "Input method": "Cách nhập dữ liệu",
    "Single record": "Một bản ghi",
    "CSV batch": "Dự đoán hàng loạt (CSV)",
    "Compare all available models": "So sánh tất cả mô hình",
    "Model": "Mô hình",
    "Input values must use the same numeric encoding and feature units used when the models were trained.": "Dùng cùng cách mã hóa số và đơn vị như dữ liệu huấn luyện.",
    "Enter model input": "Nhập dữ liệu cho mô hình",
    "Use the numeric values prepared for model training. The model files do not include the original category-to-number mapping.": "Nhập giá trị số đã mã hóa như lúc huấn luyện. Các file mô hình không lưu bảng mã hóa danh mục gốc.",
    "Predict": "Dự đoán",
    "The models expect different feature sets. Select one model at a time for this input.": "Các mô hình yêu cầu bộ đặc trưng khác nhau. Hãy chọn từng mô hình để dự đoán.",
    "Prediction results": "Kết quả dự đoán",
    "Prediction": "Dự đoán",
    "Prediction overview": "Tổng quan dự đoán",
    "Predicted class counts": "Số bản ghi theo lớp dự đoán",
    "Counts are based on the rows in the uploaded CSV.": "Biểu đồ thống kê số dòng thuộc mỗi lớp trong CSV đã tải lên.",
    "Rows processed": "Số dòng đã xử lý",
    "Class": "Lớp",
    "Model self-evaluation": "Tự đánh giá mô hình",
    "Evaluation metrics": "Các chỉ số đánh giá",
    "Accuracy": "Độ chính xác tổng thể",
    "Precision (class 1)": "Precision (lớp 1)",
    "Recall (class 1)": "Recall (lớp 1)",
    "F1 (class 1)": "F1 (lớp 1)",
    "Confusion matrix": "Ma trận nhầm lẫn",
    "Actual class": "Lớp thực tế",
    "Predicted class": "Lớp dự đoán",
    "Evaluation requires an actual target column. Add `Churn Value` (0/1) or `Churn Label` (Yes/No) to the CSV.": "Cần có cột nhãn thực tế để đánh giá. Hãy thêm `Churn Value` (0/1) hoặc `Churn Label` (Yes/No) vào CSV.",
    "No usable actual labels were found in the target column.": "Không tìm thấy nhãn thực tế hợp lệ trong cột mục tiêu.",
    "Accuracy is the overall correct share. Precision, recall, and F1 are calculated for class 1 (churn).": "Accuracy là tỷ lệ dự đoán đúng tổng thể. Precision, Recall và F1 được tính cho lớp 1 (rời mạng).",
    "Scores on the training CSV can be overly optimistic; use a held-out test set for an unbiased evaluation.": "Điểm trên CSV huấn luyện có thể cao hơn thực tế; hãy dùng tập kiểm tra riêng để đánh giá khách quan.",
    "Score a CSV file": "Dự đoán từ tệp CSV",
    "Upload the original training CSV or a model-ready CSV. The app selects the 20 model features, encodes text categories from the training data, ignores extra columns such as churn labels, and fills blank Total Charges with 0 only when Tenure Months is 0.": "Tải CSV gốc dùng để huấn luyện hoặc CSV đã mã hóa sẵn. App chọn 20 đặc trưng của model, mã hóa danh mục chữ, bỏ qua cột dư như nhãn Churn và chỉ điền Total Charges trống bằng 0 khi Tenure Months bằng 0.",
    "Download CSV template": "Tải mẫu CSV",
    "Choose a CSV": "Chọn tệp CSV",
    "CSV is missing required columns: ": "CSV còn thiếu các cột bắt buộc: ",
    "The models expect different feature sets. Select one model at a time to score this CSV.": "Các mô hình yêu cầu bộ đặc trưng khác nhau. Hãy chọn từng mô hình để dự đoán CSV.",
    "Score CSV": "Dự đoán CSV",
    "Required feature columns must contain numeric values without blanks.": "Các cột đặc trưng bắt buộc phải có giá trị số và không được để trống.",
    "Could not read CSV:": "Không đọc được CSV:",
    "Download predictions": "Tải kết quả dự đoán",
    "Model outputs show the class labels and probabilities stored by each classifier. Confirm the class meaning from your training labels before presenting results as churn / no churn.": "Kết quả hiển thị nhãn lớp và xác suất do mô hình trả về. Hãy đối chiếu nhãn với dữ liệu huấn luyện trước khi diễn giải thành rời mạng hoặc tiếp tục sử dụng.",
}

FEATURE_LABELS_VI = {
    "city": "Thành phố", "gender": "Giới tính", "senior_citizen": "Khách hàng cao tuổi",
    "partner": "Bạn đời", "dependents": "Người phụ thuộc", "tenure_months": "Thời gian sử dụng (tháng)",
    "phone_service": "Dịch vụ điện thoại", "multiple_lines": "Nhiều đường dây", "internet_service": "Dịch vụ Internet",
    "online_security": "Bảo mật trực tuyến", "online_backup": "Sao lưu trực tuyến", "device_protection": "Bảo vệ thiết bị",
    "tech_support": "Hỗ trợ kỹ thuật", "streaming_tv": "Truyền hình trực tuyến", "streaming_movies": "Phim trực tuyến",
    "contract": "Hợp đồng", "paperless_billing": "Hóa đơn điện tử", "payment_method": "Phương thức thanh toán",
    "monthly_charges": "Phí hàng tháng", "total_charges": "Tổng phí",
}


st.set_page_config(
    page_title="Telecom Churn · Model Demo",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

with st.sidebar:
    language = st.selectbox("Language / Ngôn ngữ", ["English", "Tiếng Việt"], index=1)


def tr(text: str) -> str:
    return VI_TRANSLATIONS.get(text, text) if language == "Tiếng Việt" else text

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700;800&display=swap');
    :root { --ink: #eaf1f5; --muted: #93a4b2; --line: rgba(176,202,217,.16); }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: radial-gradient(ellipse at 8% 0%, #193c49 0, transparent 35%), #0b141b; color: var(--ink); }
    [data-testid="stSidebar"] { background: #101e27; border-right: 1px solid var(--line); }
    .hero { padding: 1.7rem 0 1.1rem; border-bottom: 1px solid var(--line); margin-bottom: 1.3rem; }
    .eyebrow { color: #59d7bd; font: 500 .76rem 'DM Mono', monospace; letter-spacing: .16em; text-transform: uppercase; }
    .hero h1 { color: var(--ink); font-size: clamp(2rem, 4vw, 3.1rem); letter-spacing: -.055em; line-height: 1.05; margin: .45rem 0; }
    .hero p { color: var(--muted); max-width: 680px; margin: 0; }
    .metric-card { background: linear-gradient(145deg, rgba(27,53,64,.88), rgba(17,31,40,.96)); border: 1px solid var(--line); border-radius: 15px; padding: 1.1rem 1.2rem; min-height: 112px; }
    .metric-label { color: var(--muted); font-size: .82rem; }
    .metric-value { color: var(--ink); font-size: 1.45rem; font-weight: 700; margin-top: .35rem; }
    .mono { font-family: 'DM Mono', monospace; }
    .stButton > button[kind="primary"] { background: #59d7bd; color: #09211f; border: 0; font-weight: 700; }
    div[data-testid="stForm"] { border: 1px solid var(--line); border-radius: 14px; padding: 1rem; background: rgba(16,30,39,.65); }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained models…")
def load_models() -> tuple[dict[str, Any], dict[str, str]]:
    models: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for name, path in MODEL_FILES.items():
        if name == "XGBoost" and XGBOOST_JSON.exists():
            try:
                from xgboost import XGBClassifier

                model = XGBClassifier()
                model.load_model(XGBOOST_JSON)
                models[name] = model
                continue
            except Exception as exc:
                errors[name] = f"Could not load {XGBOOST_JSON.name}: {exc}"
                continue
        if not path.exists():
            errors[name] = f"Missing file: {path.name}"
            continue
        try:
            models[name] = joblib.load(path)
        except Exception as exc:  # show dependency/version issues in the app
            errors[name] = f"Could not load {path.name}: {exc}"
    return models, errors


@st.cache_resource(show_spinner="Loading Logistic Regression and SVM…")
def load_logreg_svm_bundle() -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    models: dict[str, Any] = {}
    errors: dict[str, str] = {}
    if not LOGREG_SVM_METADATA.exists():
        return models, {}, {"LogReg/SVM": f"Missing file: {LOGREG_SVM_METADATA.name}"}
    try:
        with LOGREG_SVM_METADATA.open(encoding="utf-8") as file:
            metadata = json.load(file)
    except Exception as exc:
        return models, {}, {"LogReg/SVM metadata": str(exc)}

    for name, path in LOGREG_SVM_FILES.items():
        if not path.exists():
            errors[name] = f"Missing file: {path.name}"
            continue
        try:
            models[name] = joblib.load(path)
        except Exception as exc:
            errors[name] = f"Could not load {path.name}: {exc}"
    return models, metadata, errors


def model_columns(model: Any) -> list[str]:
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return [str(x) for x in names]

    names = getattr(model, "feature_name_", None)
    if names is not None:
        return [str(x) for x in names]

    booster = getattr(model, "booster_", None)
    if booster is not None and hasattr(booster, "feature_name"):
        names = booster.feature_name()
        if names:
            return [str(x) for x in names]

    if hasattr(model, "get_booster"):
        try:
            names = model.get_booster().feature_names
            if names:
                return [str(x) for x in names]
        except Exception:
            pass

    count = getattr(model, "n_features_in_", None)
    if count is None and hasattr(model, "get_booster"):
        try:
            count = int(model.get_booster().num_features())
        except Exception:
            pass
    if count == len(KNOWN_FEATURES):
        return KNOWN_FEATURES.copy()
    if count:
        return [f"feature_{i + 1}" for i in range(int(count))]
    return KNOWN_FEATURES.copy()


def canonical_feature(name: str) -> str:
    return "_".join(str(name).strip().replace("\u00a0", " ").split()).casefold()


def score_model(model: Any, frame: pd.DataFrame) -> pd.DataFrame:
    expected = model_columns(model)
    source_columns = {canonical_feature(column): column for column in frame.columns}
    missing = [column for column in expected if canonical_feature(column) not in source_columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    x = frame.loc[:, [source_columns[canonical_feature(column)] for column in expected]].copy()
    x.columns = expected
    prediction = model.predict(x)
    classes = list(getattr(model, "classes_", []))
    result = pd.DataFrame({"Prediction": prediction}, index=frame.index)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)
        if not classes:
            classes = list(range(probabilities.shape[1]))
        for index, label in enumerate(classes):
            result[f"Class {label} probability"] = probabilities[:, index]
    return result


@st.cache_data
def training_category_maps() -> dict[str, dict[str, int]]:
    """Build LabelEncoder-style maps from the project's original training CSV."""
    if not TRAIN_DATA_PATH.exists():
        return {}
    training = pd.read_csv(TRAIN_DATA_PATH)
    training.columns = [canonical_feature(column) for column in training.columns]
    maps: dict[str, dict[str, int]] = {}
    for column in training.columns:
        if column in NUMERIC_FEATURES:
            continue
        values = training[column].dropna().astype("string").str.strip()
        categories = sorted(values.unique().tolist())
        maps[column] = {category: index for index, category in enumerate(categories)}
    return maps


def prepare_csv_features(frame: pd.DataFrame, schema: list[str]) -> pd.DataFrame:
    """Select the model's features and encode raw text categories from the train CSV."""
    prepared = frame.loc[:, schema].copy()
    category_maps = training_category_maps()
    for column in schema:
        source = prepared[column]
        numeric = pd.to_numeric(source, errors="coerce")
        present = source.notna() & source.astype("string").str.strip().ne("")
        is_numeric = numeric[present].notna().all()

        if column in NUMERIC_FEATURES or is_numeric:
            if column == "total_charges":
                zero_tenure = pd.to_numeric(prepared["tenure_months"], errors="coerce").eq(0)
                numeric = numeric.mask(numeric.isna() & zero_tenure, 0.0)
            prepared[column] = numeric
            continue

        categories = category_maps.get(column)
        if categories is None:
            raise ValueError(f"No category mapping is available for '{column}'. Keep the original training CSV beside app.py.")
        labels = source.astype("string").str.strip()
        encoded = labels.map(categories)
        unknown = labels.notna() & encoded.isna()
        if unknown.any():
            examples = ", ".join(map(str, labels[unknown].unique()[:5]))
            raise ValueError(f"Unknown category in '{column}': {examples}")
        prepared[column] = encoded

    # LightGBM does not accept pandas Arrow extension dtypes such as int64[pyarrow].
    # Convert each feature to a regular NumPy-backed pandas column before prediction.
    for column in schema:
        prepared[column] = pd.Series(prepared[column].to_numpy(), index=prepared.index)

    return prepared


def is_churn_class(value: Any) -> bool:
    text = str(value).strip().casefold()
    if text in {"1", "yes", "true", "churn"}:
        return True
    if text in {"0", "no", "false", "not churn", "no churn"}:
        return False
    try:
        return float(text) == 1.0
    except ValueError:
        return False


def render_vertical_model_chart(frame: pd.DataFrame) -> None:
    """Draw vertical stacked bars with readable horizontal model labels."""
    chart_data = frame.copy()
    chart_data.index = chart_data.index.map(str)
    model_names = chart_data.index.tolist()
    chart_data.index.name = "Model"
    long_data = chart_data.reset_index().melt(
        id_vars="Model", var_name="Metric", value_name="Value"
    )
    chart = (
        alt.Chart(long_data)
        .mark_bar()
        .encode(
            x=alt.X(
                "Model:N",
                sort=model_names,
                title=None,
                axis=alt.Axis(labelAngle=0, labelOverlap=False, labelLimit=240, labelPadding=8),
            ),
            y=alt.Y("Value:Q", title=None, stack="zero"),
            color=alt.Color("Metric:N", title=None, legend=alt.Legend(orient="bottom")),
            tooltip=[
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("Metric:N", title="Metric"),
                alt.Tooltip("Value:Q", title="Value", format=".3f"),
            ],
        )
        .properties(height=max(300, min(520, 55 * len(model_names) + 80)))
    )
    st.altair_chart(chart, use_container_width=True)


def score_classic_csv(model: Any, frame: pd.DataFrame) -> pd.DataFrame:
    """Adapt a classic estimator to the common CSV prediction result schema."""
    schema = [canonical_feature(column) for column in model_columns(model)]
    prepared = prepare_csv_features(frame, schema)
    if prepared.isna().any().any():
        raise ValueError("Required model input has missing or non-numeric values.")

    raw = score_model(model, prepared)
    classes = list(getattr(model, "classes_", []))
    churn_probability = pd.Series(np.nan, index=raw.index, dtype="float64")
    if classes:
        churn_index = next((i for i, label in enumerate(classes) if is_churn_class(label)), None)
        if churn_index is not None:
            probability_column = f"Class {classes[churn_index]} probability"
            if probability_column in raw:
                churn_probability = pd.to_numeric(raw[probability_column], errors="coerce")

    predictions = pd.Series(raw["Prediction"], index=raw.index)
    binary_predictions = predictions.map(lambda value: 1 if is_churn_class(value) else 0).astype("int64")
    return pd.DataFrame({
        "Prediction": binary_predictions,
        "Decision": np.where(binary_predictions.eq(1), "Churn", "Not churn"),
        "Churn probability": churn_probability,
        "Not churn probability": 1.0 - churn_probability,
        "Decision threshold": np.nan,
    }, index=frame.index)


def prepare_logreg_svm_features(bundle: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Prepare raw or ordinal-coded customer rows for the saved sklearn pipelines."""
    metadata = bundle["metadata"]
    raw_features = metadata["raw_input_features"]
    source_columns = {canonical_feature(column): column for column in frame.columns}
    missing = [column for column in raw_features if canonical_feature(column) not in source_columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))

    prepared = frame.loc[:, [source_columns[canonical_feature(column)] for column in raw_features]].copy()
    prepared.columns = raw_features
    categorical_options = metadata["categorical_options"]
    for column, choices in categorical_options.items():
        allowed = {str(value).strip().casefold(): str(value) for value in choices}
        converted = []
        for value in prepared[column]:
            if pd.isna(value) or str(value).strip() == "":
                converted.append(np.nan)
                continue
            label = str(value).strip()
            matched = allowed.get(label.casefold())
            if matched is not None:
                converted.append(matched)
                continue
            numeric_code = pd.to_numeric(pd.Series([label]), errors="coerce").iloc[0]
            if pd.notna(numeric_code) and float(numeric_code).is_integer():
                code = int(numeric_code)
                if 0 <= code < len(choices):
                    converted.append(choices[code])
                    continue
            raise ValueError(f"Unknown category in '{column}': {label}")
        prepared[column] = converted

    numeric_columns = [column for column in raw_features if column not in categorical_options]
    for column in numeric_columns:
        prepared[column] = pd.to_numeric(prepared[column].replace(r"^\s*$", np.nan, regex=True), errors="coerce")
        if column == "Total Charges":
            zero_tenure = pd.to_numeric(prepared["Tenure Months"], errors="coerce").eq(0)
            prepared[column] = prepared[column].mask(prepared[column].isna() & zero_tenure, 0.0)
        median = metadata.get("numerical_ranges", {}).get(column, {}).get("median")
        if median is not None:
            prepared[column] = prepared[column].fillna(float(median))

    tenure = prepared["Tenure Months"].astype(float)
    monthly = prepared["Monthly Charges"].astype(float)
    total = prepared["Total Charges"].astype(float)
    avg_spend = total.div(tenure.where(tenure.ne(0))).fillna(monthly)
    charge_ratio = monthly.div(avg_spend.where(avg_spend.ne(0))).fillna(1.0)
    service_columns = [
        "Phone Service", "Multiple Lines", "Internet Service", "Online Security",
        "Online Backup", "Device Protection", "Tech Support", "Streaming TV", "Streaming Movies",
    ]
    total_services = pd.DataFrame({
        column: prepared[column].astype("string").str.strip().str.casefold().eq("yes").astype("int64")
        for column in service_columns
    }).sum(axis=1)

    # Keep supplied engineered values when a model-ready CSV already has them.
    original_columns = {canonical_feature(column): column for column in frame.columns}
    engineered = {
        "Avg_Monthly_Spend": avg_spend,
        "Charge_Ratio": charge_ratio,
        "Total_Services": total_services,
    }
    for column, values in engineered.items():
        source = original_columns.get(canonical_feature(column))
        if source is not None:
            supplied = pd.to_numeric(frame[source], errors="coerce")
            values = supplied.fillna(values)
        prepared[column] = values

    return prepared


def score_logreg_svm_csv(bundle: dict[str, Any], model_name: str, frame: pd.DataFrame) -> pd.DataFrame:
    model = bundle["models"][model_name]
    prepared = prepare_logreg_svm_features(bundle, frame)
    classes = list(getattr(model, "classes_", []))
    if not hasattr(model, "predict_proba"):
        raise ValueError(f"{model_name} does not provide probabilities.")
    probabilities = model.predict_proba(prepared)
    churn_index = next((index for index, label in enumerate(classes) if is_churn_class(label)), None)
    if churn_index is None:
        raise ValueError(f"Could not find the churn class for {model_name}.")
    churn_probability = probabilities[:, churn_index]
    predictions = pd.to_numeric(model.predict(prepared), errors="raise").astype("int64")
    return pd.DataFrame({
        "Prediction": predictions,
        "Decision": np.where(predictions == 1, "Churn", "Not churn"),
        "Churn probability": churn_probability,
        "Not churn probability": 1.0 - churn_probability,
        "Decision threshold": np.nan,
    }, index=frame.index)


def build_model_registry(
    models: dict[str, Any],
    neural_bundle: dict[str, Any] | None,
    logreg_svm_bundle: dict[str, Any] | None = None,
    churn_text_features: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Register each model with its required CSV columns and one batch-scoring callback."""
    registry: dict[str, dict[str, Any]] = {}
    for name, estimator in models.items():
        registry[name] = {
            "columns": [canonical_feature(column) for column in model_columns(estimator)],
            "score_csv": lambda frame, estimator=estimator: score_classic_csv(estimator, frame),
        }
    if neural_bundle is not None:
        for name in neural_bundle["models"]:
            registry[name] = {
                "columns": [canonical_feature(column) for column in CAT_COLUMNS + NUM_COLUMNS],
                "score_csv": lambda frame, model_name=name: predict_churn_batch(neural_bundle, model_name, frame),
            }
    if logreg_svm_bundle is not None:
        for name in logreg_svm_bundle["models"]:
            registry[name] = {
                "columns": [
                    canonical_feature(column)
                    for column in logreg_svm_bundle["metadata"]["raw_input_features"]
                ],
                "score_csv": lambda frame, model_name=name: score_logreg_svm_csv(
                    logreg_svm_bundle, model_name, frame
                ),
            }
    if churn_text_features:
        name = "BERT Churn Classifier"
        registry[name] = {
            "columns": [canonical_feature(column) for column in churn_text_features],
            "score_csv": lambda frame: score_lazy_churn_text_csv(churn_text_features, frame),
        }
    return registry


def score_lazy_churn_text_csv(input_features: list[str], frame: pd.DataFrame) -> pd.DataFrame:
    with st.spinner(
        "Đang tải BERT và dự đoán CSV…" if language != "English" else "Loading BERT and scoring CSV…"
    ):
        bundle = load_bert_churn_model(tuple(input_features))
        progress_text = "Tiến độ BERT" if language != "English" else "BERT progress"
        progress = st.progress(0.0, text=progress_text)
        try:
            return predict_churn_text_batch(
                bundle,
                frame,
                progress_callback=lambda done, total: progress.progress(
                    done / total,
                    text=f"{progress_text}: {done:,}/{total:,} batches",
                ),
            )
        finally:
            progress.empty()


def render_churn_text_single_predictor(
    input_features: list[str] | None,
    load_error: str,
    metadata: dict[str, Any] | None,
) -> None:
    """Render a customer input form for the saved BERT churn classifier."""
    st.markdown("### Dự đoán bằng BERT" if language != "English" else "### Predict with BERT Churn Classifier")
    st.caption(
        "Nhập thông tin khách hàng để xem xác suất và kết luận rời mạng."
        if language != "English"
        else "Enter customer and service details to see the churn probability and decision."
    )
    if input_features is None:
        st.warning(
            ("Không tải được mô hình BERT: " if language != "English" else "Could not load BERT churn model: ")
            + load_error
        )
        return
    if metadata is None:
        st.warning(
            "Cần metadata đầu vào trong Logreg_n_SVM/model_metadata.json để hiển thị form."
            if language != "English"
            else "Input metadata from Logreg_n_SVM/model_metadata.json is required for this form."
        )
        return

    category_options = metadata["categorical_options"]
    numerical_ranges = metadata["numerical_ranges"]
    raw_record: dict[str, Any] = {}
    with st.form("bert_churn_single_input"):
        input_columns = st.columns(4)
        for index, feature in enumerate(input_features):
            label = FEATURE_LABELS_VI.get(canonical_feature(feature), feature.replace("_", " ").title()) if language != "English" else feature
            with input_columns[index % len(input_columns)]:
                if feature in category_options:
                    raw_record[feature] = st.selectbox(
                        label,
                        category_options[feature],
                        key=f"bert_churn_cat_{canonical_feature(feature)}",
                    )
                else:
                    ranges = numerical_ranges[feature]
                    raw_record[feature] = st.number_input(
                        label,
                        min_value=float(ranges["min"]),
                        max_value=float(ranges["max"]),
                        value=float(ranges["median"]),
                        step=1.0 if feature in {"Tenure Months", "CLTV"} else 0.01,
                        key=f"bert_churn_num_{canonical_feature(feature)}",
                    )
        submitted = st.form_submit_button(
            "Dự đoán churn" if language != "English" else "Predict churn",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            with st.spinner("Đang tải BERT và dự đoán…" if language != "English" else "Loading BERT and predicting…"):
                bundle = load_bert_churn_model(tuple(input_features))
                scored = predict_churn_text_batch(bundle, pd.DataFrame([raw_record])).iloc[0]
            result_cols = st.columns([1, 2])
            result_cols[0].metric(
                "Xác suất churn" if language != "English" else "Churn probability",
                f"{scored['Churn probability']:.1%}",
            )
            if scored["Prediction"] == 1:
                result_cols[1].error(
                    "Dự đoán: Rời mạng (Churn)" if language != "English" else "Predicted: Churn"
                )
            else:
                result_cols[1].success(
                    "Dự đoán: Không rời mạng" if language != "English" else "Predicted: Not churn"
                )
            st.progress(
                float(scored["Churn probability"]),
                text=(
                    f"Ngưỡng phân loại: {float(scored['Decision threshold']):.1%}"
                    if language != "English"
                    else f"Classification threshold: {float(scored['Decision threshold']):.1%}"
                ),
            )
        except Exception as exc:
            st.error(("Dự đoán thất bại: " if language != "English" else "Prediction failed: ") + str(exc))


def render_neural_single_predictor(neural_bundle: dict[str, Any] | None, neural_error: str) -> None:
    """Render the one-customer neural form only in single-record mode."""
    st.markdown("### Dự đoán bằng Transformer & LSTM" if language != "English" else "### Predict with Transformer & LSTM")
    st.caption(
        "Nhập thông tin khách hàng để xem xác suất rời mạng và nhãn phân loại." if language != "English"
        else "Enter customer details to see the churn probability and predicted class."
    )
    if neural_bundle is None:
        st.warning(
            ("Không tải được mô hình deep learning: " if language != "English" else "Could not load deep learning models: ")
            + neural_error
        )
        return

    model_options = list(neural_bundle["models"])
    picked_dl_model = st.selectbox(
        "Chọn mô hình" if language != "English" else "Choose a model",
        model_options,
        key="dl_model_choice",
    )
    metrics = neural_bundle["metrics"][picked_dl_model]
    metric_cols = st.columns(4)
    metric_labels = [
        ("AUC_ROC", "AUC-ROC"),
        ("Accuracy", "Độ chính xác"),
        ("Precision_Churn", "Precision churn"),
        ("Recall_Churn", "Recall churn"),
    ]
    for col, (key, vi_label) in zip(metric_cols, metric_labels):
        col.metric(vi_label if language != "English" else key.replace("_", " "), f"{metrics[key]:.1%}")

    with st.form("deep_learning_churn_input"):
        st.markdown("#### Thông tin dịch vụ" if language != "English" else "#### Customer and service details")
        record: dict[str, Any] = {}
        feature_cols = st.columns(4)
        for index, (feature, choices) in enumerate(zip(CAT_COLUMNS, neural_bundle["categories"])):
            label = feature if language == "English" else FEATURE_LABELS_VI.get(canonical_feature(feature), feature)
            with feature_cols[index % len(feature_cols)]:
                record[feature] = st.selectbox(label, choices, key=f"dl_cat_{index}")

        st.markdown("#### Phí và thời gian sử dụng" if language != "English" else "#### Tenure and charges")
        for index, feature in enumerate(NUM_COLUMNS):
            label = feature if language == "English" else FEATURE_LABELS_VI.get(canonical_feature(feature), feature)
            with feature_cols[index]:
                record[feature] = st.number_input(
                    label,
                    min_value=0.0,
                    value=0.0,
                    step=1.0 if feature == "Tenure Months" else 5.0,
                    key=f"dl_num_{index}",
                )
        submitted_dl = st.form_submit_button(
            "Dự đoán churn" if language != "English" else "Predict churn",
            type="primary",
            use_container_width=True,
        )

    if submitted_dl:
        try:
            probability, predicted_class, threshold = predict_churn(neural_bundle, picked_dl_model, record)
            result_cols = st.columns([1, 2])
            result_cols[0].metric(
                "Khả năng rời đi" if language != "English" else "Churn probability",
                f"{probability:.1%}",
            )
            if predicted_class == 1:
                result_cols[1].error("Có khả năng rời mạng (Churn)" if language != "English" else "Predicted: Churn")
            else:
                result_cols[1].success("Có khả năng tiếp tục sử dụng (Not churn)" if language != "English" else "Predicted: Not churn")
            st.progress(probability, text=(
                f"Ngưỡng phân loại: {threshold:.1%}" if language != "English"
                else f"Classification threshold: {threshold:.1%}"
            ))
        except Exception as exc:
            st.error(("Không thể dự đoán: " if language != "English" else "Prediction failed: ") + str(exc))


def render_logreg_svm_single_predictor(bundle: dict[str, Any] | None, load_errors: dict[str, str]) -> None:
    """Render raw-category single-record inputs for Logistic Regression and SVM."""
    st.markdown("### Dự đoán bằng Logistic Regression & SVM" if language != "English" else "### Predict with Logistic Regression & SVM")
    st.caption(
        "Nhập thuộc tính khách hàng; các đặc trưng suy diễn sẽ được tạo tự động." if language != "English"
        else "Enter customer attributes; engineered features are created automatically."
    )
    if bundle is None or not bundle["models"]:
        st.warning(
            ("Không tải được mô hình Logistic Regression/SVM: " if language != "English" else "Could not load Logistic Regression/SVM: ")
            + "; ".join(f"{name}: {error}" for name, error in load_errors.items())
        )
        return

    name = st.selectbox(
        "Chọn mô hình" if language != "English" else "Choose a model",
        list(bundle["models"]),
        key="logreg_svm_single_model",
    )
    metric_model_name = {
        "Logistic Regression (SMOTE)": "LogReg + SMOTE",
        "SVM (RBF) + class_weight": "SVM (RBF) + class_weight",
    }[name]
    metrics = next((row for row in bundle["metadata"]["test_metrics"] if row["Model"] == metric_model_name), None)
    if metrics:
        metric_cols = st.columns(4)
        for col, key, label_en, label_vi in zip(
            metric_cols,
            ["ROC-AUC", "Accuracy", "Precision (Churn)", "Recall (Churn)"],
            ["ROC-AUC", "Accuracy", "Precision churn", "Recall churn"],
            ["ROC-AUC", "Độ chính xác", "Precision churn", "Recall churn"],
        ):
            col.metric(label_en if language == "English" else label_vi, f"{metrics[key]:.1%}")

    metadata = bundle["metadata"]
    with st.form("logreg_svm_single_input"):
        raw_record: dict[str, Any] = {}
        input_columns = st.columns(4)
        category_options = metadata["categorical_options"]
        numerical_ranges = metadata["numerical_ranges"]
        for index, feature in enumerate(metadata["raw_input_features"]):
            label = feature if language == "English" else FEATURE_LABELS_VI.get(canonical_feature(feature), feature)
            with input_columns[index % len(input_columns)]:
                if feature in category_options:
                    raw_record[feature] = st.selectbox(
                        label,
                        category_options[feature],
                        key=f"logreg_svm_cat_{canonical_feature(feature)}",
                    )
                else:
                    ranges = numerical_ranges[feature]
                    step = 1.0 if feature == "Tenure Months" else 0.01 if feature in {"Latitude", "Longitude"} else 1.0
                    raw_record[feature] = st.number_input(
                        label,
                        min_value=float(ranges["min"]),
                        max_value=float(ranges["max"]),
                        value=float(ranges["median"]),
                        step=step,
                        key=f"logreg_svm_num_{canonical_feature(feature)}",
                    )
        submitted = st.form_submit_button(
            "Dự đoán churn" if language != "English" else "Predict churn",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            scored = score_logreg_svm_csv(bundle, name, pd.DataFrame([raw_record])).iloc[0]
            result_cols = st.columns([1, 2])
            result_cols[0].metric(
                "Khả năng rời đi" if language != "English" else "Churn probability",
                f"{scored['Churn probability']:.1%}",
            )
            if scored["Prediction"] == 1:
                result_cols[1].error("Có khả năng rời mạng (Churn)" if language != "English" else "Predicted: Churn")
            else:
                result_cols[1].success("Có khả năng tiếp tục sử dụng (Not churn)" if language != "English" else "Predicted: Not churn")
        except Exception as exc:
            st.error(("Không thể dự đoán: " if language != "English" else "Prediction failed: ") + str(exc))


def extract_actual_labels(frame: pd.DataFrame) -> pd.Series | None:
    """Read the ground-truth churn target when the uploaded CSV includes it."""
    if "churn_value" in frame.columns:
        return pd.to_numeric(frame["churn_value"], errors="coerce")
    if "churn_label" in frame.columns:
        labels = frame["churn_label"].astype("string").str.strip().str.casefold()
        return labels.map({"yes": 1, "no": 0, "1": 1, "0": 0})
    return None


models, load_errors = load_models()
logreg_svm_models, logreg_svm_metadata, logreg_svm_errors = load_logreg_svm_bundle()
logreg_svm_bundle = (
    {
        "models": logreg_svm_models,
        "metadata": logreg_svm_metadata,
        "metrics": {row["Model"]: row for row in logreg_svm_metadata.get("test_metrics", [])},
    }
    if logreg_svm_metadata and logreg_svm_models
    else None
)
load_errors.update({f"{name}": error for name, error in logreg_svm_errors.items()})


@st.cache_resource(show_spinner="Loading Transformer and LSTM…")
def load_deep_models() -> dict[str, Any]:
    return load_neural_bundle()


@st.cache_resource(show_spinner="Loading BERT churn model…")
def load_bert_churn_model(input_features: tuple[str, ...]) -> dict[str, Any]:
    return load_churn_text_bundle(input_features)


neural_bundle = None
neural_error = ""
try:
    neural_bundle = load_deep_models()
except ModuleNotFoundError as exc:
    missing_module = exc.name or "required package"
    neural_error = f"Missing dependency: {missing_module}"
except Exception as exc:
    neural_error = str(exc)

bert_churn_features = None
bert_churn_error = ""
if not logreg_svm_metadata:
    bert_churn_error = "Input feature metadata is unavailable."
elif not all((ROOT / "churn_model" / name).exists() for name in ("config.json", "model.pth", "preprocess.joblib")):
    bert_churn_error = "Missing one or more files in churn_model/."
else:
    bert_churn_features = list(logreg_svm_metadata["raw_input_features"])

if bert_churn_error:
    load_errors["BERT Churn Classifier"] = bert_churn_error

model_registry = build_model_registry(models, neural_bundle, logreg_svm_bundle, bert_churn_features)

st.markdown(
    f"""
    <div class="hero">
      <div class="eyebrow">{tr('Machine learning · interactive demo')}</div>
      <h1>{tr('Telecom churn lab')}</h1>
      <p>{tr('Run predictions with the trained XGBoost, Random Forest, and LightGBM models. Try a sample record or score a CSV.')}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if load_errors:
    with st.expander(tr("Model loading details"), expanded=not models):
        for name, error in load_errors.items():
            if name == "XGBoost" and "input stream corrupted" in error.lower():
                message_en = "**XGBoost:** The installed runtime cannot deserialize the Booster in this `.joblib`. Export it as `.json`/`.ubj` from the training environment."
                message_vi = "**XGBoost:** XGBoost hiện tại không thể giải mã Booster trong file `.joblib`. Hãy xuất Booster thành `.json`/`.ubj` từ môi trường huấn luyện."
                st.error(message_vi if language != "English" else message_en)
            else:
                st.error(f"**{name}:** {tr('Could not load model:')} {error}")

with st.sidebar:
    st.markdown(f"### {tr('Run a prediction')}")
    mode = st.radio(tr("Input method"), [tr("Single record"), tr("CSV batch")], horizontal=False)
    compare_label = tr("Compare all available models")
    if mode == tr("Single record"):
        selection = st.selectbox(tr("Model"), [compare_label, *models.keys()])
    else:
        selection = compare_label
    st.divider()
    st.caption(
        "CSV nhận dữ liệu gốc hoặc dữ liệu danh mục đã mã hóa." if mode == tr("CSV batch") and language != "English"
        else "Upload raw categories or model-ready encoded values." if mode == tr("CSV batch")
        else tr("Input values must use the same numeric encoding and feature units used when the models were trained.")
    )

if mode == tr("Single record"):
    render_neural_single_predictor(neural_bundle, neural_error)
    render_logreg_svm_single_predictor(logreg_svm_bundle, logreg_svm_errors)
    render_churn_text_single_predictor(bert_churn_features, bert_churn_error, logreg_svm_metadata)

if not model_registry:
    st.error(tr("No model could be loaded. Install the packages in `requirements.txt` and keep the three `.joblib` files beside `app.py`."))
    st.stop()

summary = st.columns(3)
for slot, name in zip(summary, MODEL_FILES):
    if name in models:
        estimator = models[name]
        features = model_columns(estimator)
        classes = getattr(estimator, "classes_", [])
        slot.markdown(
            f'<div class="metric-card"><div class="metric-label">{name}</div>'
            f'<div class="metric-value">{len(features)} {tr("features")}</div>'
            f'<div class="metric-label">{tr("Classes")}: {", ".join(map(str, classes)) or tr("available after prediction")}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        slot.markdown(f'<div class="metric-card"><div class="metric-label">{name}</div><div class="metric-value">{tr("Unavailable")}</div></div>', unsafe_allow_html=True)

st.write("")
if selection == compare_label:
    chosen_models = models
elif selection in models:
    chosen_models = {selection: models[selection]}
else:
    chosen_models = {}

all_schemas = {name: [canonical_feature(column) for column in model_columns(model)] for name, model in chosen_models.items()}
if all_schemas:
    schema = all_schemas[next(iter(all_schemas))]
    schemas_match = all(len(columns) == len(schema) and set(columns) == set(schema) for columns in all_schemas.values())
elif selection in model_registry:
    schema = model_registry[selection]["columns"]
    schemas_match = True
else:
    schema = next(iter(model_registry.values()))["columns"] if model_registry else KNOWN_FEATURES.copy()
    schemas_match = False

if mode == tr("Single record"):
    st.subheader(tr("Enter model input"))
    st.caption(tr("Use the numeric values prepared for model training. The model files do not include the original category-to-number mapping."))
    with st.form("single_record"):
        values: dict[str, float] = {}
        columns = st.columns(3)
        for index, feature in enumerate(schema):
            label = FEATURE_LABELS_VI.get(feature, feature.replace("_", " ").title()) if language != "English" else feature.replace("_", " ").title()
            with columns[index % len(columns)]:
                values[feature] = st.number_input(label, value=0.0, step=1.0, format="%.4f", key=f"input_{feature}")
        submitted = st.form_submit_button(tr("Predict"), type="primary", use_container_width=True)

    if submitted:
        record = pd.DataFrame([values], columns=schema)
        if selection == compare_label and not schemas_match:
            st.warning(tr("The models expect different feature sets. Select one model at a time for this input."))
        else:
            results = []
            for name, estimator in chosen_models.items():
                try:
                    row = score_model(estimator, record).iloc[0]
                    results.append({"Model": name, **row.to_dict()})
                except Exception as exc:
                    st.error(f"{name}: {exc}")
            if results:
                st.subheader(tr("Prediction results"))
                result_frame = pd.DataFrame(results)
                probability_columns = [c for c in result_frame.columns if c.endswith("probability")]
                display = result_frame.copy()
                translated_columns = {
                    "Model": tr("Model"),
                    "Prediction": tr("Prediction"),
                    **{
                        column: column.replace("Class ", "Lớp ").replace(" probability", " · xác suất")
                        if language != "English" else column
                        for column in probability_columns
                    },
                }
                display.rename(columns=translated_columns, inplace=True)
                for column in probability_columns:
                    display[translated_columns[column]] = display[translated_columns[column]].map(lambda value: f"{value:.1%}")
                st.dataframe(display, hide_index=True, use_container_width=True)
                if probability_columns:
                    chart = result_frame.set_index("Model")[probability_columns]
                    chart.rename(columns=translated_columns, inplace=True)
                    render_vertical_model_chart(chart)

else:
    st.subheader(tr("Score a CSV file"))
    st.markdown(
        "Tải CSV dữ liệu gốc hoặc CSV đã mã hóa. Cùng một file có thể chấm bằng một hay nhiều mô hình; kết quả gồm xác suất churn, nhãn dự đoán và cột đầu vào." if language != "English"
        else "Upload the original raw CSV or an encoded model-ready CSV. Score one or more models from the same file; results include churn probability, predicted label, and the original input columns."
    )
    available_csv_models = list(model_registry)
    if neural_bundle is None and neural_error:
        st.warning(
            ("Transformer/LSTM chưa sẵn sàng: " if language != "English" else "Transformer/LSTM unavailable: ")
            + neural_error
        )
    selected_csv_models = st.multiselect(
        "Chọn mô hình để chạy" if language != "English" else "Models to run",
        options=available_csv_models,
        default=available_csv_models,
        key="csv_model_selection",
        help="Mặc định chạy tất cả mô hình đã nạp thành công." if language != "English" else "All successfully loaded models are selected by default.",
    )
    if selected_csv_models:
        st.caption(("Sẽ chạy: " if language != "English" else "Will run: ") + ", ".join(selected_csv_models))
    else:
        st.info("Hãy chọn ít nhất một mô hình." if language != "English" else "Select at least one model.")
    selected_csv_specs = {name: model_registry[name] for name in selected_csv_models if name in model_registry}
    required_csv_columns = list(dict.fromkeys(
        column for spec in selected_csv_specs.values() for column in spec["columns"]
    ))

    template_row: dict[str, Any] = {feature: 0 for feature in required_csv_columns}
    for column, categories in zip(CAT_COLUMNS, neural_bundle["categories"] if neural_bundle else []):
        canonical = canonical_feature(column)
        if canonical in template_row and categories:
            template_row[canonical] = categories[0]
    if logreg_svm_bundle is not None:
        for column, ranges in logreg_svm_bundle["metadata"].get("numerical_ranges", {}).items():
            canonical = canonical_feature(column)
            if canonical in template_row:
                template_row[canonical] = ranges["median"]
    for column, categories in training_category_maps().items():
        if column in template_row and template_row[column] == 0 and categories:
            template_row[column] = next(iter(categories))
    template = pd.DataFrame([template_row], columns=required_csv_columns).to_csv(index=False).encode("utf-8")
    st.download_button(tr("Download CSV template"), template, file_name="model_input_template.csv", mime="text/csv")
    uploaded = st.file_uploader(tr("Choose a CSV"), type=["csv"], disabled=not selected_csv_specs)
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            batch.columns = [canonical_feature(column) for column in batch.columns]
            duplicate_columns = batch.columns[batch.columns.duplicated()].unique().tolist()
            if duplicate_columns:
                raise ValueError("Duplicate columns after normalization: " + ", ".join(duplicate_columns))
            st.dataframe(batch.head(8), use_container_width=True)
            missing = [column for column in required_csv_columns if column not in batch.columns]
            if missing:
                st.error(tr("CSV is missing required columns: ") + ", ".join(missing))
            elif st.button(tr("Score CSV"), type="primary", disabled=not selected_csv_specs):
                batch_counts: dict[str, pd.Series] = {}
                evaluation_rows = []
                combined_results = []
                actual_labels = extract_actual_labels(batch)
                labeled_rows = actual_labels.notna() if actual_labels is not None else None
                y_true = actual_labels.loc[labeled_rows].astype("int64").to_numpy() if labeled_rows is not None and labeled_rows.any() else None

                for name, spec in selected_csv_specs.items():
                    try:
                        scored = spec["score_csv"](batch)
                        scored["Prediction"] = pd.to_numeric(scored["Prediction"], errors="raise").astype("int64")
                        batch_counts[name] = scored["Prediction"].value_counts()
                        result_with_input = pd.concat(
                            [batch.reset_index(drop=True), scored.reset_index(drop=True)], axis=1
                        )
                        result_with_input.insert(0, "Model", name)
                        export_result = result_with_input.rename(columns={
                            "Churn probability": "Churn probability (%)",
                            "Not churn probability": "Not churn probability (%)",
                            "Decision threshold": "Decision threshold (%)",
                        }).copy()
                        for percentage_column in (
                            "Churn probability (%)",
                            "Not churn probability (%)",
                            "Decision threshold (%)",
                        ):
                            if percentage_column in export_result:
                                export_result[percentage_column] = export_result[percentage_column] * 100
                        combined_results.append(export_result)

                        display = result_with_input.copy()
                        if language != "English":
                            display.rename(columns={
                                "Model": "Mô hình",
                                "Prediction": "Mã dự đoán",
                                "Decision": "Kết luận",
                                "Churn probability": "Xác suất churn",
                                "Not churn probability": "Xác suất không churn",
                                "Decision threshold": "Ngưỡng phân loại",
                            }, inplace=True)
                        st.markdown(f"#### {tr('Prediction results')} · {name}")
                        preview = display.head(200).copy()
                        percentage_columns = {
                            "Churn probability", "Not churn probability", "Decision threshold",
                            "Xác suất churn", "Xác suất không churn", "Ngưỡng phân loại",
                        }
                        for column in percentage_columns.intersection(preview.columns):
                            preview[column] = pd.to_numeric(preview[column], errors="coerce").map(
                                lambda value: f"{value:.1%}" if pd.notna(value) else ""
                            )
                        if len(display) > len(preview):
                            st.caption(
                                f"Hiển thị 200 dòng đầu; file tải xuống có đủ {len(display):,} dòng." if language != "English"
                                else f"Showing the first 200 rows; downloads contain all {len(display):,} rows."
                            )
                        st.dataframe(preview, hide_index=True, use_container_width=True)
                        st.download_button(
                            f"{tr('Download predictions')} · {name}",
                            export_result.to_csv(index=False).encode("utf-8-sig"),
                            file_name=f"{name.lower().replace(' ', '_')}_predictions.csv",
                            mime="text/csv",
                            key=f"download_{name}",
                        )

                        if y_true is not None:
                            y_pred = scored.loc[labeled_rows, "Prediction"].astype("int64").to_numpy()
                            evaluation_rows.append({
                                "Model": name,
                                "Accuracy": accuracy_score(y_true, y_pred),
                                "Precision (class 1)": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
                                "Recall (class 1)": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
                                "F1 (class 1)": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
                            })
                    except Exception as exc:
                        st.error(f"{name}: {exc}")

                if combined_results:
                    combined = pd.concat(combined_results, ignore_index=True)
                    st.download_button(
                        "Tải toàn bộ kết quả" if language != "English" else "Download all model results",
                        combined.to_csv(index=False).encode("utf-8-sig"),
                        file_name="all_model_predictions.csv",
                        mime="text/csv",
                        key="download_all_model_predictions",
                    )
                    chart_rows = []
                    for model_name, counts in batch_counts.items():
                        chart_rows.append({
                            tr("Model"): model_name,
                            f"{tr('Class')} 0 · Not churn": int(counts.get(0, 0)),
                            f"{tr('Class')} 1 · Churn": int(counts.get(1, 0)),
                        })
                    st.subheader(tr("Prediction overview"))
                    st.metric(tr("Rows processed"), f"{len(batch):,}")
                    class_chart = pd.DataFrame(chart_rows).set_index(tr("Model"))
                    render_vertical_model_chart(class_chart)

                st.subheader(tr("Model self-evaluation"))
                if actual_labels is None:
                    st.info(tr("Evaluation requires an actual target column. Add `Churn Value` (0/1) or `Churn Label` (Yes/No) to the CSV."))
                elif labeled_rows is None or not labeled_rows.any():
                    st.info(tr("No usable actual labels were found in the target column."))
                elif evaluation_rows:
                    st.caption(tr("Accuracy is the overall correct share. Precision, recall, and F1 are calculated for class 1 (churn)."))
                    evaluation = pd.DataFrame(evaluation_rows).set_index("Model")
                    evaluation_display = evaluation.rename(columns={
                        "Accuracy": tr("Accuracy"),
                        "Precision (class 1)": tr("Precision (class 1)"),
                        "Recall (class 1)": tr("Recall (class 1)"),
                        "F1 (class 1)": tr("F1 (class 1)"),
                    })
                    st.dataframe(evaluation_display.style.format("{:.1%}"), use_container_width=True)
                    render_vertical_model_chart(evaluation)
        except Exception as exc:
            st.error(f"{tr('Could not read CSV:')} {exc}")

st.divider()
st.caption(tr("Model outputs show the class labels and probabilities stored by each classifier. Confirm the class meaning from your training labels before presenting results as churn / no churn."))
