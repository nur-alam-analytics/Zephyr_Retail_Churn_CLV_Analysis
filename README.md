# Zephyr Retail Solutions | Customer Churn & Historical Spend Analysis

An end-to-end, reproducible portfolio case study demonstrating data-quality assessment, customer analytics, imbalanced churn classification, model validation and commercial interpretation.

> **Business scenario:** Zephyr Retail Solutions is fictional. The dataset's external source, collection process and usage rights are not documented. This is an independent portfolio exercise, not a client engagement or evidence about a named retailer. Findings are limited to the supplied dataset.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-2.0+-150458?logo=pandas&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white">
</p>

## Executive overview

The project examines a customer snapshot containing 5,015 raw rows and 218 churn labels (4.35%). It combines structured data-quality checks, exploratory customer analysis and a training-fold comparison of an interpretable Logistic Regression baseline against a class-weighted Random Forest challenger.

The modeling workflow has been rebuilt so that median/mode imputation, scaling and categorical encoding are learned only from training records and independently refitted inside each cross-validation fold. The holdout threshold is selected from out-of-fold training scores, not optimized against holdout outcomes.

The notebook reports ROC-AUC, average precision, precision/recall, F1, balanced accuracy, top-decile precision, churn capture and lift against the holdout prevalence. This is more informative for a rare churn outcome than accuracy alone.

## Latest executed results

The notebook was executed successfully in [GitHub Actions](https://github.com/nur-alam-analytics/Zephyr_Retail_Churn_CLV_Analysis/actions/runs/47618737633). The class-weighted Logistic Regression model was selected over the Random Forest challenger using training-fold average precision.

| Holdout measure | Result |
|---|---:|
| ROC-AUC | **0.7843** |
| Average precision | **0.2831** |
| Precision in the top 10% of risk scores | **20.0%** |
| Churn cases captured in the top 10% | **45.5%** |
| Lift over holdout churn prevalence | **4.55×** |

Five-fold training CV average precision was **0.2554 ± 0.0497**. The full metrics, model comparison and validation notes are in the [evaluation report](results/churn-validation-report.md) and [machine-readable summary](results/churn-validation-summary.json).

These are retrospective results from this dataset, not prospective client outcomes. The dataset has no documented event timestamps or prediction horizon, so the analysis cannot prove advance warning or production readiness.

## Business questions

1. How is recorded churn distributed across the customer snapshot?
2. Which customer attributes are associated with the churn label?
3. How does an interpretable classifier rank customers in an untouched holdout?
4. What does a fixed 10% review-capacity scenario capture?
5. How do customer characteristics relate to historical cumulative spend?
6. What additional data would be needed for prospective retention decisions?

## Dataset

The included CSV contains 5,015 raw records and 11 columns.

| Field | Description |
|---|---|
| `CustomerID` | Customer identifier |
| `Age` | Age in years |
| `Gender` | Recorded gender category |
| `Region` | Recorded region |
| `Income` | Annual income field |
| `Months_Subscribed` | Recorded subscription tenure |
| `Total_Spend` | Historical cumulative spend to date |
| `Customer_Service_Calls` | Recorded support contacts |
| `Rating_Score` | Satisfaction rating |
| `Payment_Method` | Recorded payment method |
| `Churn` | 1 = churn label, 0 = retained label |

The notebook identifies duplicate records, duplicate customer IDs, missing ratings, invalid negative income and inconsistent categories. Cleaning and modeling preparation are distinct: the model frame is rebuilt from raw records, and missing values remain missing until the training pipeline fits its imputers.

## Validation approach

### 1. Data preparation
- Remove exact duplicate rows and duplicate customer IDs using a documented keep-first rule.
- Standardize category labels and convert impossible negative income values to missing.
- Preserve missing model inputs until the train/test split.

### 2. Leakage-safe preprocessing
- Median imputation and scaling for numeric fields.
- Most-frequent imputation and one-hot encoding for categorical fields.
- Fit all learned transformations on training data only.
- Refit the full preprocessing-and-model pipeline independently in each stratified cross-validation fold.

### 3. Model evaluation
- Class-weighted Logistic Regression and Random Forest compared using five-fold cross-validation on training records only.
- Candidate selected by mean cross-validated average precision, before the holdout is evaluated.
- Stratified 80/20 train/holdout split.
- Threshold selected from out-of-fold training probabilities for an illustrative 10% review-capacity scenario.
- Untouched holdout evaluation using ROC-AUC, average precision, precision, recall, F1 and balanced accuracy.
- Top-decile precision, churn capture and lift compared with holdout churn prevalence.
- A constant-score prevalence baseline for interpreting average precision.

### 4. Business interpretation
The analysis distinguishes ranking quality from the number of alerts a team can review. The 10% capacity scenario is illustrative, not an optimized commercial threshold. It does not estimate retention lift, revenue saved or campaign profitability.

## Important interpretation limits

- **No temporal validation:** the CSV has no event dates, observation timestamp or defined churn prediction horizon. It cannot establish that the features were available before churn.
- **Unknown feature timing:** service contacts, satisfaction, tenure and spend may have been recorded after or alongside the churn label.
- **Unknown provenance:** the source, collection process and usage rights are not documented.
- **Historical spend is not CLV:** `Total_Spend` is cumulative spend to date, not a forecast of future revenue, contribution margin or customer lifetime value.
- **No causal or campaign claims:** associations do not prove causes; no controlled retention experiment is included.
- **No production claim:** this model is not validated for live customer scoring, automated outreach or retention-budget allocation.

A production-grade study would require documented source lineage, a prediction date, features measured before that date, a defined future churn horizon, later-period validation, calibration assessment, drift monitoring and controlled intervention measurement.

## Run the analysis

### Local Jupyter

```bash
git clone https://github.com/nur-alam-analytics/Zephyr_Retail_Churn_CLV_Analysis.git
cd Zephyr_Retail_Churn_CLV_Analysis
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
cd notebooks
jupyter notebook Zephyr_Retail_Churn_CLV_Analysis.ipynb
```

Run all cells from top to bottom. The notebook reads the CSV from the repository's `data/` folder when started from the `notebooks/` directory.

### Google Colab

1. Download the notebook and CSV from this repository.
2. Upload both to Colab, preserving the notebook and data paths, or update `DATA_PATH` in Module 2.
3. Run all cells.

## Repository structure

```
.
├── data/
│   └── zephyr_customer_data.csv
├── notebooks/
│   └── Zephyr_Retail_Churn_CLV_Analysis.ipynb
├── .github/
│   └── workflows/
│       └── churn-validation.yml
├── requirements.txt
└── LICENSE
```

## Technology

Python · pandas · NumPy · scikit-learn · SciPy · statsmodels · Matplotlib · Seaborn · Jupyter

## Portfolio positioning

This project demonstrates a disciplined analytics workflow: data quality before modeling, fold-local preprocessing, class-imbalance-aware evaluation, transparent review-capacity assumptions and explicit limits on what the evidence can support.
