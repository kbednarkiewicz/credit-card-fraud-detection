# Credit Card Fraud Detection

End-to-end machine learning project for detecting fraudulent credit card transactions on a highly imbalanced dataset, featuring exploratory data analysis, model comparison, hyperparameter and threshold tuning, SHAP explainability, and a FastAPI inference service.

## Dataset Overview
The dataset contains transactions made by credit cards by European cardholders over a two-day period in September 2013. In this dataset we have 492 frauds out of 284,807 transactions. The dataset is highly unbalanced, the positive class (frauds) account for 0.172% of all transactions.
Because of the severe class imbalance, accuracy is not a reliable metric. Models are evaluated primarily on **PR-AUC (Average Precision)** and **F1-score**, with classification thresholds tuned via 5-fold stratified cross-validation.

> Source of the dataset: [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Repository Structure

```text
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI REST API for fraud prediction
│   └── model_artifact.joblib    # Final model, threshold and metadata
├── notebooks/
│   ├── EDA.ipynb                # Data cleaning, class imbalance and feature analysis
│   ├── modeling.ipynb           # Baseline Logistic Regression, Random Forest and XGBoost
│   └── tuning.ipynb             # Hyperparameter search, threshold tuning & SHAP
├── .gitignore
├── LICENSE
└── requirements.txt
```

## Key Findings and Results

1. Exploratory Data Analysis
Identified and removed 1,081 duplicate rows (1,854 rows involved in duplicate groups: 1,822 legitimate and 32 fraudulent transactions) before train/test splitting (80/20 stratified split) to prevent data leakage. Found strong separation between classes across key PCA features (V17, V14, V12, V10, V4, V11).

2. Model Comparison

| Model | Optimal Threshold | PR-AUC | Precision | Recall | F1-score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Tuned) | `1.0000` | `0.6719` | `0.8571` | `0.7579` | `0.8045` |
| Random Forest | `0.4367` | `0.7678` | `0.8675` | `0.7579` | `0.8090` |
| XGBoost (Default) | `0.9670` | `0.8068` | `0.9324` | `0.7263` | `0.8166` |
| XGBoost (Tuned) | `0.5327` | `0.8295` | `0.9494` | `0.7895` | `0.8621` |

3. Final Model & Evaluation
Tuned XGBoost using RandomizedSearchCV and calibrated the decision cutoff with TunedThresholdClassifierCV (optimal threshold = 0.5327).

**Final Test Set Performance:**
- **PR-AUC:** `0.8295`
- **F1-score:** `0.8621`
- **Precision:** `0.9494`
- **Recall:** `0.7895`

Used SHAP (PermutationExplainer) to interpret global feature importance (V14, V4, V10, V12) and local single-transaction predictions.

## Getting started
**1. Clone the repository and set up the environment**

```bash
git clone https://github.com/kbednarkiewicz/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

Linux/MacOS:
```bash
python -m venv .venv
source .venv/bin/activate
```

Install the dependencies:
```bash
pip install -r requirements.txt
```

**2. Run the FastAPI Service**
Start the inference server from the project root:
```bash
uvicorn app.main:app --reload
```

The API will be available at:

API: http://127.0.0.1:8000

Swagger UI: http://127.0.0.1:8000/docs

**3. Reproducing the Results**

Download creditcard.csv from the Kaggle dataset.

Place the file in the project's data/ directory:

data/creditcard.csv

Run the notebooks in the following order:
```text
EDA.ipynb → modeling.ipynb → tuning.ipynb
```
## Tech Stack
- **Data & ML:** Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, joblib
- **Visualization:** Matplotlib, seaborn
- **API & Deployment:** FastAPI, Uvicorn, Pydantic