from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from deep_learning import CAT_COLUMNS, NUM_COLUMNS, load_neural_bundle, predict_churn


ROOT = Path(__file__).resolve().parent
MODEL_FILES = {
    "XGBoost": ROOT / "xgb_model.joblib",
    "Random Forest": ROOT / "rf_model.joblib",
    "LightGBM": ROOT / "lgb_model.joblib",
}
XGBOOST_JSON = ROOT / "xgb_model.json"
TRAIN_DATA_PATH = ROOT / "IBM_Telco_customer_churn_IBM_dataset.csv"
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


def extract_actual_labels(frame: pd.DataFrame) -> pd.Series | None:
    """Read the ground-truth churn target when the uploaded CSV includes it."""
    if "churn_value" in frame.columns:
        return pd.to_numeric(frame["churn_value"], errors="coerce")
    if "churn_label" in frame.columns:
        labels = frame["churn_label"].astype("string").str.strip().str.casefold()
        return labels.map({"yes": 1, "no": 0, "1": 1, "0": 0})
    return None


models, load_errors = load_models()


@st.cache_resource(show_spinner="Loading Transformer and LSTM…")
def load_deep_models() -> dict[str, Any]:
    return load_neural_bundle()


neural_bundle = None
neural_error = ""
try:
    neural_bundle = load_deep_models()
except ModuleNotFoundError as exc:
    missing_module = exc.name or "required package"
    neural_error = f"Missing dependency: {missing_module}"
except Exception as exc:
    neural_error = str(exc)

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

st.markdown("### Dự đoán bằng Transformer & LSTM" if language != "English" else "### Predict with Transformer & LSTM")
st.caption(
    "Nhập thông tin khách hàng để xem xác suất rời mạng và nhãn phân loại." if language != "English"
    else "Enter customer details to see the churn probability and predicted class."
)

if neural_bundle is None:
    if "Missing dependency: torch" in neural_error:
        st.warning(
            "Môi trường đang chạy chưa cài PyTorch. Cài bằng `python -m pip install -r requirements.txt` rồi khởi động lại Streamlit. Nếu dùng Streamlit Cloud, hãy đẩy `requirements.txt` lên nhánh triển khai và Reboot app." if language != "English"
            else "PyTorch is missing from this app environment. Run `python -m pip install -r requirements.txt` and restart Streamlit. On Streamlit Cloud, push `requirements.txt` to the deployed branch and reboot the app."
        )
        st.code("python -m pip install -r requirements.txt", language="bash")
    elif "Missing dependency: tab_transformer_pytorch" in neural_error:
        st.warning(
            "Thiếu package tab-transformer-pytorch. Hãy triển khai commit mới có `requirements.txt` rồi Reboot app." if language != "English"
            else "The tab-transformer-pytorch package is missing. Deploy the commit containing the updated `requirements.txt`, then reboot the app."
        )
    else:
        st.warning(
            ("Không tải được mô hình deep learning: " if language != "English" else "Could not load deep learning models: ")
            + neural_error
        )
else:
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

if not models:
    if neural_bundle is None:
        st.error(tr("No model could be loaded. Install the packages in `requirements.txt` and keep the three `.joblib` files beside `app.py`."))
    else:
        st.info("Các mô hình cổ điển chưa tải được; phần dự đoán Transformer/LSTM ở trên vẫn dùng được." if language != "English" else "The classic models did not load; the Transformer/LSTM demo above is available.")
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
with st.sidebar:
    st.markdown(f"### {tr('Run a prediction')}")
    mode = st.radio(tr("Input method"), [tr("Single record"), tr("CSV batch")], horizontal=False)
    compare_label = tr("Compare all available models")
    selection = st.selectbox(tr("Model"), [compare_label, *models.keys()])
    st.divider()
    st.caption(tr("Input values must use the same numeric encoding and feature units used when the models were trained."))

if selection == compare_label:
    chosen_models = models
else:
    chosen_models = {selection: models[selection]}

all_schemas = {name: [canonical_feature(column) for column in model_columns(model)] for name, model in chosen_models.items()}
schema = all_schemas[next(iter(all_schemas))]
schemas_match = all(len(columns) == len(schema) and set(columns) == set(schema) for columns in all_schemas.values())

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
                    st.bar_chart(chart, use_container_width=True)

else:
    st.subheader(tr("Score a CSV file"))
    st.markdown(tr("Upload the original training CSV or a model-ready CSV. The app selects the 20 model features, encodes text categories from the training data, ignores extra columns such as churn labels, and fills blank Total Charges with 0 only when Tenure Months is 0."))
    template = pd.DataFrame([{feature: 0 for feature in schema}]).to_csv(index=False).encode("utf-8")
    st.download_button(tr("Download CSV template"), template, file_name="model_input_template.csv", mime="text/csv")
    uploaded = st.file_uploader(tr("Choose a CSV"), type=["csv"])
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            batch.columns = [canonical_feature(column) for column in batch.columns]
            st.dataframe(batch.head(8), use_container_width=True)
            missing = [column for column in schema if column not in batch.columns]
            if missing:
                st.error(tr("CSV is missing required columns: ") + ", ".join(missing))
            elif selection == compare_label and not schemas_match:
                st.warning(tr("The models expect different feature sets. Select one model at a time to score this CSV."))
            elif st.button(tr("Score CSV"), type="primary"):
                prepared = prepare_csv_features(batch, schema)
                if prepared.isna().any().any():
                    st.error(tr("Required feature columns must contain numeric values without blanks."))
                else:
                    batch_counts = {}
                    evaluation_rows = []
                    confusion_matrices = {}
                    actual_labels = extract_actual_labels(batch)
                    labeled_rows = actual_labels.notna() if actual_labels is not None else None
                    for name, estimator in chosen_models.items():
                        try:
                            scored = score_model(estimator, prepared)
                            batch_counts[name] = scored["Prediction"].value_counts()
                            if actual_labels is not None and labeled_rows.any():
                                y_true = actual_labels.loc[labeled_rows].astype("int64").to_numpy()
                                y_pred = pd.to_numeric(scored.loc[labeled_rows, "Prediction"], errors="coerce").astype("int64").to_numpy()
                                evaluation_rows.append({
                                    "Model": name,
                                    "Accuracy": accuracy_score(y_true, y_pred),
                                    "Precision (class 1)": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
                                    "Recall (class 1)": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
                                    "F1 (class 1)": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
                                })
                                confusion_matrices[name] = confusion_matrix(y_true, y_pred, labels=[0, 1])
                            scored.insert(0, "Model", name)
                            scored_display = scored.copy()
                            local_columns = {
                                "Model": tr("Model"),
                                "Prediction": tr("Prediction"),
                                **{
                                    column: column.replace("Class ", "Lớp ").replace(" probability", " · xác suất")
                                    if language != "English" else column
                                    for column in scored.columns if column.endswith("probability")
                                },
                            }
                            scored_display.rename(columns=local_columns, inplace=True)
                            st.markdown(f"#### {tr('Prediction results')} · {name}")
                            st.dataframe(scored_display, use_container_width=True)
                            st.download_button(
                                f"{tr('Download predictions')} · {name}",
                                scored.to_csv(index=False).encode("utf-8"),
                                file_name=f"{name.lower().replace(' ', '_')}_predictions.csv",
                                mime="text/csv",
                                key=f"download_{name}",
                            )
                        except Exception as exc:
                            st.error(f"{name}: {exc}")
                    if batch_counts:
                        class_labels = sorted(
                            {label for counts in batch_counts.values() for label in counts.index},
                            key=lambda label: str(label),
                        )
                        chart_rows = []
                        for model_name, counts in batch_counts.items():
                            row = {tr("Model"): model_name}
                            row.update({f"{tr('Class')} {label}": int(counts.get(label, 0)) for label in class_labels})
                            chart_rows.append(row)
                        class_chart = pd.DataFrame(chart_rows).set_index(tr("Model"))
                        st.subheader(tr("Prediction overview"))
                        st.caption(tr("Counts are based on the rows in the uploaded CSV."))
                        st.metric(tr("Rows processed"), f"{len(prepared):,}")
                        st.bar_chart(class_chart, use_container_width=True)
                    st.subheader(tr("Model self-evaluation"))
                    if actual_labels is None:
                        st.info(tr("Evaluation requires an actual target column. Add `Churn Value` (0/1) or `Churn Label` (Yes/No) to the CSV."))
                    elif not labeled_rows.any():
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
                        st.bar_chart(evaluation, use_container_width=True)
                        for name, matrix in confusion_matrices.items():
                            st.markdown(f"**{name} · {tr('Confusion matrix')}**")
                            matrix_frame = pd.DataFrame(
                                matrix,
                                index=[f"{tr('Actual class')} 0", f"{tr('Actual class')} 1"],
                                columns=[f"{tr('Predicted class')} 0", f"{tr('Predicted class')} 1"],
                            )
                            st.dataframe(matrix_frame, use_container_width=True)
                        st.caption(tr("Scores on the training CSV can be overly optimistic; use a held-out test set for an unbiased evaluation."))
        except Exception as exc:
            st.error(f"{tr('Could not read CSV:')} {exc}")

st.divider()
st.caption(tr("Model outputs show the class labels and probabilities stored by each classifier. Confirm the class meaning from your training labels before presenting results as churn / no churn."))
