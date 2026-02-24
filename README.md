# Credit Risk Prediction Pipeline

## Project Overview

This project builds an **end-to-end machine learning pipeline** for predicting **credit risk** (loan default status) using structured financial and demographic data.

The system performs:

- **Data preprocessing**
- **Feature transformation**
- **Model training**
- **Model evaluation**
- **Artifact serialization** for deployment

Two classification models are implemented:

- **Logistic Regression**
- **Decision Tree Classifier**

All preprocessing and modeling steps are integrated using **Scikit-learn Pipelines** to ensure reproducibility and clean workflow management.

---

## Problem Statement

Financial institutions must assess the risk of loan default before approving credit applications. The objective of this project is to build a **supervised classification system** that predicts whether a loan applicant is likely to default.

**Target Variable:** `loan_status` _(Binary classification)_

---

## Dataset Description

The dataset contains borrower-level financial and demographic information.

### Numerical Features

| Feature | Description |
|---|---|
| `person_age` | Age of the applicant |
| `person_income` | Annual income |
| `person_emp_length` | Employment length (years) |
| `loan_amnt` | Loan amount requested |
| `loan_int_rate` | Loan interest rate |
| `loan_percent_income` | Loan amount as % of income |
| `cb_person_cred_hist_length` | Credit history length |

### Categorical Features

- `person_home_ownership`
- `loan_intent`
- `loan_grade`
- `cb_person_default_on_file`

### Target

- `loan_status`

---

## System Architecture

The modeling system follows a structured pipeline architecture:

1. **Data Loading**
2. **Train-Test Split** _(Stratified)_
3. **Target Encoding**
4. **Preprocessing** via `ColumnTransformer`
5. **Model Training**
6. **Evaluation**
7. **Artifact Saving**

> All preprocessing steps are encapsulated inside the model pipelines to prevent data leakage.

---

## Preprocessing Strategy

### Numerical Pipeline

- Missing Value Imputation _(Mean Strategy)_
- Log Transformation (`np.log1p`)
- Min-Max Scaling

### Categorical Pipeline

- Missing Value Imputation _(Most Frequent)_
- Ordinal Encoding _(with unknown category handling)_

All transformations are applied using a `ColumnTransformer`.

---

## Models Implemented

### 1. Logistic Regression

- **Solver:** `liblinear`
- Suitable for linear decision boundaries
- Provides probability estimates

### 2. Decision Tree Classifier

- **Max Depth:** `5`
- Captures non-linear relationships
- Interpretable structure

---

## Evaluation Metrics

The models are evaluated using:

- **Accuracy**
- **ROC-AUC Score**
- **Confusion Matrix**

> Evaluation is performed on a stratified **30% test split**.

---

## Pipeline Design

Each model is wrapped inside a **Scikit-learn Pipeline**:

```
Preprocessor → Classifier
```

This ensures:

- **No data leakage**
- **Consistent transformations** during inference
- **Easy deployment**
- **Clean experiment tracking**

**Training:**

```python
pipeline.fit(X_train, y_train)
```

**Prediction:**

```python
pipeline.predict(X_test)
```

---

## Saved Artifacts

The following artifacts are serialized using `joblib`:

| Artifact | Description |
|---|---|
| `logistic_pipeline.joblib` | Trained Logistic Regression pipeline |
| `decision_tree_pipeline.joblib` | Trained Decision Tree pipeline |
| `target_encoder.joblib` | Fitted target encoder |

> These artifacts allow direct reuse for inference without retraining.

---

## Installation

```bash
pip install pandas numpy scikit-learn joblib
```

---

## How to Run

1. Place `credit_risk_dataset.csv` in the project directory.

2. Run the script:

```bash
python credit_risk_pipeline.py
```

3. Model evaluation metrics will be printed.
4. Trained pipelines will be saved automatically.

---

## Project Structure

```
credit-risk-project/
│
├── credit_risk_pipeline.py
├── credit_risk_dataset.csv
├── logistic_pipeline.joblib
├── decision_tree_pipeline.joblib
├── target_encoder.joblib
└── README.md
```

---

## Technical Highlights

- **Clean pipeline-based architecture**
- **Proper train-test stratification**
- **Log transformation** for skew handling
- **Robust categorical encoding** with unknown handling
- **Model persistence** for deployment readiness

---

## Future Improvements

- Hyperparameter tuning using `GridSearchCV`
- Cross-validation evaluation
- Feature importance analysis
- Model explainability (**SHAP / LIME**)
- Deployment via **Streamlit** or **FastAPI**
- Class imbalance handling techniques