# Chronic Kidney Disease (CKD) Prediction

<p align="center">
  <strong>A two-stage Machine Learning application for educational CKD risk classification</strong>
</p>

<p align="center">
  <a href="https://ckd-medical-project.streamlit.app/">Live Demo</a> ·
  <a href="https://github.com/mosta3aGam2L/CKD_medical_project">GitHub Repository</a>
</p>

---

## Project Overview

This project explores a **two-stage Machine Learning approach** for classifying Chronic Kidney Disease (CKD) using selected patient-related clinical measurements. It combines a notebook-based experimentation workflow with a Streamlit application that accepts user inputs and displays model predictions.

The application first estimates whether the submitted record belongs to the healthy or diseased group. When the first stage predicts the diseased group, a second model predicts the corresponding CKD stage and displays the stage probabilities.

> **Medical disclaimer:** This is an educational Machine Learning project, not a medical device or diagnostic tool. Its predictions must not be used to diagnose, treat, or make healthcare decisions. Always consult a qualified healthcare professional for medical assessment.

## Live Application

Try the deployed Streamlit application:

**[Open CKD Predictor](https://ckd-medical-project.streamlit.app/)**

The app provides a form for entering the model's input features and displays:

- The Stage 1 probability of belonging to the diseased group.
- The decision threshold used by the first-stage classifier.
- The predicted CKD stage when the first stage indicates disease.
- The conditional class probabilities for the second stage.
- A summary of the submitted input values.

## How the Model Works

The prediction workflow is divided into two stages:

### Stage 1 — Healthy vs. Diseased

A binary classifier estimates the probability that an input record belongs to the diseased group. The notebook compares Logistic Regression, Decision Tree, Random Forest, and Stacking models across preprocessing variants. The selected Stage 1 model is **Logistic Regression**.

A threshold of **0.30** is used instead of the default 0.50. The notebook selects this threshold through a recall-focused process that limits the drop in precision relative to the 0.50 baseline.

### Stage 2 — CKD Stage Classification

This stage runs only when Stage 1 classifies the record as diseased. It predicts one of four categories:

- Mild CKD (Stage 1–2)
- Moderate CKD (Stage 3)
- Severe CKD (Stage 4)
- Kidney Failure (Stage 5)

The notebook compares Logistic Regression, Decision Tree, Random Forest, and Stacking models. **Random Forest** is selected for Stage 2 based on the highest Macro F1 score in the model comparison.

### Preprocessing Workflow

The notebook evaluates preprocessing configurations that include:

1. Median imputation for missing values.
2. Feature scoring/selection with `SelectKBest` and mutual information.
3. Feature scaling with `StandardScaler`.
4. PCA and non-PCA variants for comparison.
5. Model comparison, validation, and threshold selection.

The fitted preprocessing objects and both trained models are exported together as a single Joblib bundle so the application can apply the same transformations before prediction.

## Input Features

The Streamlit form collects 10 inputs:

| Feature | Description |
|---|---|
| Gender | Encoded gender value |
| Sodium | Sodium measurement |
| Chloride | Chloride measurement |
| Potassium | Potassium measurement |
| Bicarbonate | Bicarbonate measurement |
| Total Protein | Total protein measurement |
| BMI | Body Mass Index |
| Triglycerides | Triglycerides measurement |
| Heart Rate | Heart rate |
| Platelet Count | Platelet count |

The application displays units and uses the dataset's minimum, median, and maximum values to configure the numeric input controls. Confirm the measurement units and category encodings against the dataset documentation before interpreting any output.

## Model Evaluation

The notebook reports the evaluation of each stage separately. These figures are **not a single end-to-end accuracy score** and should not be interpreted as a validated clinical performance claim.

### Stage 1 — Binary Classification

| Metric | Test Result |
|---|---:|
| Selected model | Logistic Regression |
| Decision threshold | 0.30 |
| Accuracy | 84.34% |
| Diseased Recall | 89.21% |
| Diseased Precision | 63.20% |
| Diseased F1-score | 73.99% |
| Macro F1-score | 81.39% |

### Stage 2 — CKD Stage Classification

| Metric | Test Result |
|---|---:|
| Selected model | Random Forest |
| Accuracy | 82.16% |
| Macro Recall | 83.71% |
| Macro F1-score | 84.14% |

Stage 2 is evaluated on the diseased subset, after filtering out healthy records. Its results are therefore conditional on reaching the second stage.

### Stage 2 — Per-Class Results

| CKD Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Mild CKD (Stage 1–2) | 0.97 | 0.76 | 0.85 |
| Moderate CKD (Stage 3) | 0.64 | 0.94 | 0.76 |
| Severe CKD (Stage 4) | 0.88 | 0.79 | 0.83 |
| Kidney Failure (Stage 5) | 0.99 | 0.86 | 0.92 |

These values are reproduced from the evaluation outputs saved in the project notebook. Performance on other data may differ.

> **Note:** in a feature-importance check (shuffling one input at a time on the dataset), the Stage 1 model depended almost entirely on **Bicarbonate**. Shuffling it dropped the ROC-AUC from about 0.96 to about 0.52, while shuffling any other input changed it by less than 0.001. See [Limitations](#limitations-and-future-improvements).

## Tech Stack

- **Python** — application and model development
- **Pandas** and **NumPy** — data processing
- **Scikit-learn** — preprocessing, model training, validation, and evaluation
- **Joblib** — serialization and loading of the trained model bundle
- **Streamlit** — interactive web application
- **Jupyter Notebook** — experimentation and model development

## Repository Structure

```text
CKD_medical_project/
│
├── app.py
├── requirements.txt
├── export_model_cell.py
├── CKD_machine_learning_Project_(2).ipynb
├── README.md
│
└── model/
    └── ckd_model.joblib
```

## Run Locally

> Requires **Python 3.13** (the version used for development and deployment).

### 1. Clone the repository

```bash
git clone https://github.com/mosta3aGam2L/CKD_medical_project.git
cd CKD_medical_project
```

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

### 4. Check the model file

Make sure the trained model bundle exists at:

```text
model/ckd_model.joblib
```

### 5. Start the Streamlit app

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that URL in your browser.

## Re-training and Exporting the Model

The notebook expects a dataset file named `CKD.csv` in its working directory. The dataset file is not included in this repository; obtain it from the dataset provider and ensure you have permission to use it.

To reproduce the model:

1. Open `CKD_machine_learning_Project_(2).ipynb` in Jupyter Notebook or Google Colab.
2. Place `CKD.csv` in the notebook's working directory.
3. Run the notebook cells in order so the preprocessing objects, selected models, and threshold are created.
4. Execute the final export cell (the code is also provided in `export_model_cell.py`).
5. Ensure the exported file is placed at `model/ckd_model.joblib`, which is the path expected by `app.py`.

### Important: Scikit-learn Version Compatibility

The model bundle is serialized with Joblib and contains Scikit-learn estimators. Scikit-learn does not guarantee that models saved with one version can be safely loaded with a different version. The current bundle was exported with **Scikit-learn 1.9.0**, so `requirements.txt` pins `scikit-learn==1.9.0` (together with fixed versions of the other libraries). Loading it with a different version can fail with errors such as `Tree.__cinit__` in `sklearn/tree/_tree.pyx`.

When retraining and exporting, update `requirements.txt` to match the environment used for the export, then redeploy the app.

Only load Joblib files that you trust.

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub, including `model/ckd_model.joblib` and the pinned `requirements.txt`.
2. On [share.streamlit.io](https://share.streamlit.io), choose **New app** and select the repository, branch and `app.py`.
3. Under **Advanced settings**, select **Python 3.13**. The Python version can only be chosen when the app is created; to change it, delete the app and create it again.
4. Click **Deploy**.

## Limitations and Future Improvements

- **Dependence on a single feature:** the model relies almost entirely on Bicarbonate. Changing the other inputs has very little effect on the prediction.
- **Likely synthetic data:** the dataset has very regular value ranges and integer-rounded lab values, so the reported metrics are not clinical evidence.

- Validate the model on an independent, appropriately documented dataset.
- Add end-to-end evaluation of the full two-stage prediction path.
- Document the dataset source, collection context, and feature definitions.
- Verify all clinical units and encoded categories against the dataset documentation.
- Add explainability tools and additional model monitoring.
- Improve automated testing and deployment checks.

## Author

**Mostafa Anany**  
 AI Engineer 

- GitHub: [mosta3aGam2L](https://github.com/mosta3aGam2L)
- LinkedIn: [Mostafa Anany](https://www.linkedin.com/in/mostafa-anany-eng/)

---

*Built as an educational Machine Learning project to explore clinical-data preprocessing, two-stage classification, model evaluation, and Streamlit deployment.*