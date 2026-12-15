from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CKD Predictor", page_icon="🩺", layout="centered")

# ------------------------------------------------------------------
# 1) Load everything the notebook trained (saved by export_model_cell.py)
# ------------------------------------------------------------------
MODEL_PATH = Path(r"F:\CKD_project\model\ckd_model.joblib").parent / "ckd_model.joblib"

# ------------------------------------------------------------------
# 1) Load trained model bundle
# ------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "ckd_model.joblib"


@st.cache_resource
def load_bundle(model_path):
    return joblib.load(model_path)


if not MODEL_PATH.is_file():
    st.error(
        f"Model file not found at: {MODEL_PATH}\n\n"
        "Make sure model/ckd_model.joblib exists in the project folder."
    )
    st.stop()

B = load_bundle(str(MODEL_PATH))

FEATURES = B["features"]
DISEASE_ORDER = B["disease_order"]
THRESHOLD = B["stage1_threshold"]
RANGES = B["ranges"]


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}\n\n"
             "Run the notebook, then run the export cell to create ckd_model.joblib "
             "and put it in the same folder as app.py.")
    st.stop()

B = load_bundle()
FEATURES = B["features"]
DISEASE_ORDER = B["disease_order"]
THRESHOLD = B["stage1_threshold"]
RANGES = B["ranges"]  # {feature: (min, median, max)}

# ------------------------------------------------------------------
# 2) Input definitions (label + unit + Arabic name + widget type)
#    Units are the usual clinical ones - double-check against your dataset source.
# ------------------------------------------------------------------
INPUT_INFO = {
    "Sodium":         ("Sodium (الصوديوم)",               "mmol/L", "int"),
    "Chloride":       ("Chloride (الكلوريد)",             "mmol/L", "int"),
    "Potassium":      ("Potassium (البوتاسيوم)",          "mmol/L", "int"),
    "Bicarbonate":    ("Bicarbonate (البيكربونات)",       "mmol/L", "int"),
    "Total_Protein":  ("Total Protein (البروتين الكلي)",  "g/dL",   "float2"),
    "BMI":            ("BMI (مؤشر كتلة الجسم)",           "kg/m²",  "float1"),
    "Triglycerides":  ("Triglycerides (الدهون الثلاثية)", "mg/dL",  "int"),
    "Heart_Rate":     ("Heart Rate (معدل ضربات القلب)",   "bpm",    "int"),
    "Platelet_Count": ("Platelet Count (الصفائح الدموية)", "/µL",    "int"),
}

# TODO: confirm which code means which gender in YOUR dataset (0/1) and edit here.
GENDER_OPTIONS = {"Female (أنثى)": 0, "Male (ذكر)": 1}


def predict_ckd(user_values: dict):
    """Same logic as predict_ckd() in the notebook, but using the saved bundle."""
    row = pd.DataFrame([user_values])[FEATURES]

    # ---- Stage 1: Healthy vs Diseased ----
    x = B["imputer_1"].transform(row)
    x = B["selector_1"].transform(x)
    x = B["scaler_1"].transform(x)
    if B["pca_1"] is not None:
        x = B["pca_1"].transform(x)

    classes_1 = list(B["model_1"].classes_)
    p_diseased = B["model_1"].predict_proba(x)[0, classes_1.index("Diseased")]

    if p_diseased < THRESHOLD:
        return "Healthy Kidney", p_diseased, None

    # ---- Stage 2: which stage (only if Diseased) ----
    x2 = B["imputer_2"].transform(row)
    x2 = B["selector_2"].transform(x2)
    x2 = B["scaler_2"].transform(x2)
    if B["pca_2"] is not None:
        x2 = B["pca_2"].transform(x2)

    label = B["model_2"].predict(x2)[0]
    proba = pd.Series(B["model_2"].predict_proba(x2)[0],
                      index=B["model_2"].classes_).reindex(DISEASE_ORDER)
    return label, p_diseased, proba


def number_field(feature):
    label, unit, kind = INPUT_INFO[feature]
    lo, med, hi = RANGES[feature]
    text = f"{label} — {unit}"
    help_text = f"Dataset range: {lo:g} to {hi:g} | Default = median"
    if kind == "int":
        return st.number_input(text, min_value=int(lo), max_value=int(hi),
                               value=int(round(med)), step=1, help=help_text)
    step = 0.1 if kind == "float1" else 0.01
    return st.number_input(text, min_value=float(lo), max_value=float(hi),
                           value=float(round(med, 2)), step=step, help=help_text)


# ------------------------------------------------------------------
# 3) UI
# ------------------------------------------------------------------
st.title(" Chronic Kidney Disease Predictor")
st.caption("Two-stage model: Healthy vs Diseased → then CKD stage  |  نموذج من مرحلتين")

with st.form("ckd_form"):
    st.subheader("Patient data (بيانات المريض)")

    gender_label = st.radio("Gender (النوع)", list(GENDER_OPTIONS), horizontal=True)

    col1, col2 = st.columns(2)
    values = {"Gender": GENDER_OPTIONS[gender_label]}
    left = ["Sodium", "Chloride", "Potassium", "Bicarbonate", "Total_Protein"]
    right = ["BMI", "Triglycerides", "Heart_Rate", "Platelet_Count"]
    with col1:
        for f in left:
            values[f] = number_field(f)
    with col2:
        for f in right:
            values[f] = number_field(f)

    submitted = st.form_submit_button("Predict (تنبؤ)", type="primary", use_container_width=True)

if submitted:
    label, p_diseased, proba = predict_ckd(values)

    st.divider()
    st.subheader("Result (النتيجة)")

    if label == "Healthy Kidney":
        st.success(f"✅ {label}")
    elif label in ("Severe CKD (Stage 4)", "Kidney Failure (Stage 5)"):
        st.error(f"🚨 {label}")
    else:
        st.warning(f"⚠️ {label}")

    c1, c2 = st.columns(2)
    c1.metric("Stage 1 — Probability of CKD", f"{p_diseased * 100:.1f}%")
    c2.metric("Decision threshold", f"{THRESHOLD:.2f}")

    if proba is not None:
        st.markdown("**Stage 2 — probabilities (given the patient is diseased)**")
        st.bar_chart((proba * 100).round(2).rename("Probability %"))

    with st.expander("Input summary (ملخص المدخلات)"):
        st.dataframe(pd.DataFrame([values]).T.rename(columns={0: "Value"}))

st.info(" Educational / course project only — not a medical diagnosis. "
        "مشروع تعليمي فقط وليس تشخيصًا طبيًا.")
