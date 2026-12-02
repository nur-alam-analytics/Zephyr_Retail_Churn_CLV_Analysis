# Zephyr Retail Solutions — Customer Churn Prediction & Customer Lifetime Value Analysis

End-to-end data science project analyzing ~5,000 customer records to predict churn, estimate customer lifetime value (CLV), and translate the findings into prioritized business recommendations.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-2.0+-150458?logo=pandas&logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
</p>

---

## Overview

Zephyr Retail Solutions is a subscription-based retail business facing volatile monthly churn and inconsistent customer spending. This project builds a complete analytics workflow — from raw data quality assessment through statistical testing to two evaluated machine learning models — that answers six core business questions:

1. Which customers are most likely to churn?
2. Which factors influence churn?
3. Which customers generate the highest lifetime value?
4. Which variables significantly affect customer spending?
5. How can Zephyr reduce churn?
6. How can Zephyr increase customer lifetime value?

The deliverable is a single, fully-executable Jupyter notebook structured as 15 modules, written to consulting/portfolio standard — every visualization, statistical test, and model output is paired with a plain-English business interpretation.

## Repository Structure

```
zephyr-retail-churn-clv-analysis/
├── notebooks/
│   └── Zephyr_Retail_Churn_CLV_Analysis.ipynb   # Full analysis notebook (run top to bottom)
├── data/
│   └── zephyr_customer_data.csv                 # Raw dataset (~5,000 customer records)
├── requirements.txt                             # Python dependencies
├── LICENSE
└── README.md
```

## Dataset

| Column | Description |
|---|---|
| `CustomerID` | Unique customer identifier |
| `Age` | Customer age (years) |
| `Gender` | Customer gender |
| `Region` | North / South / East / West |
| `Income` | Annual income |
| `Months_Subscribed` | Subscription tenure in months |
| `Total_Spend` | Total spend to date (used as the CLV proxy) |
| `Customer_Service_Calls` | Number of support contacts |
| `Rating_Score` | Customer satisfaction rating (0–5) |
| `Payment_Method` | PayPal / Credit Card / Bank Transfer |
| `Churn` | 1 = churned, 0 = retained (target variable) |

The raw file contains realistic data quality issues — duplicate records, inconsistent category labels, invalid negative income values, and missing satisfaction ratings — all of which are detected and resolved transparently in the notebook (Modules 3–4) rather than assumed away.

## Notebook Structure (15 Modules)

| Module | Contents |
|---|---|
| 1 | Business Understanding — problem, objectives, scope, expected outcomes |
| 2 | Data Understanding — load, inspect, describe |
| 3 | Data Quality Assessment — missingness, duplicates, invalid values, outliers |
| 4 | Data Preprocessing — cleaning, standardization, imputation, validation |
| 5 | Exploratory Data Analysis — distributions, correlations, skewness/kurtosis |
| 6 | Bivariate & Multivariate Analysis — every predictor vs. Churn |
| 7 | Statistical Analysis — Shapiro-Wilk, Levene, t-test, Mann-Whitney U, ANOVA, Chi-square, Cramer's V |
| 8 | Feature Engineering — tenure buckets, value segments, risk flags |
| 9 | Feature Selection — correlation, VIF, mutual information, RFE, Random Forest importance |
| 10 | Data Transformation — train/test split, encoding, scaling pipeline |
| 11 | Churn Prediction — Logistic Regression (class-balanced), ROC/AUC, odds ratios |
| 12 | CLV Prediction — Multiple Linear Regression, residual diagnostics |
| 13 | Model Evaluation — learning curves, misclassification analysis, limitations |
| 14 | Business Insights Dashboard — executive summary visuals |
| 15 | Business Recommendations — retention, revenue, marketing, service, pricing |

## Key Results

**Churn Model — Logistic Regression (class-balanced)**

| Metric | Value |
|---|---|
| ROC AUC | 0.789 |
| Recall | 0.61 |
| Precision | 0.11 |
| Accuracy | 0.76 |

> Churn occurs in only ~4–5% of customers in this dataset. Because of this imbalance, the model is trained with `class_weight='balanced'` and is deliberately tuned to prioritize **Recall** over raw Accuracy — for an early-warning system, missing a true churner is far costlier than an unnecessary retention offer. The notebook documents this trade-off explicitly and shows how the decision threshold can be adjusted if Zephyr's retention outreach cost structure changes.

> **Validation note:** The notebook now places preprocessing inside the cross-validation and learning-curve pipelines so scaling and encoding are refitted within each training fold. The previously displayed mean CV AUC of 0.8084 is withdrawn because it was calculated after preprocessing had been fitted before the folds. Re-run the notebook to obtain corrected CV results. The reported 80/20 holdout metrics above are unchanged.

> **Dataset provenance:** The repository does not currently document an external source for this portfolio dataset. Treat the results as an illustrative case study, not as representative evidence about a named retailer.

**CLV Model — Multiple Linear Regression**

| Metric | Value |
|---|---|
| R² | 0.455 |
| RMSE | 483.4 |
| MAE | 384.0 |

**Top drivers identified across correlation, mutual information, RFE, and Random Forest importance:** `Customer_Service_Calls`, `Rating_Score`, `Months_Subscribed`, and `Total_Spend` consistently emerge as the strongest predictors of both churn and spend.

## How to Run

### Option 1 — Google Colab (recommended)
1. Open [Google Colab](https://colab.research.google.com).
2. Upload `notebooks/Zephyr_Retail_Churn_CLV_Analysis.ipynb`.
3. Upload `data/zephyr_customer_data.csv` to the Colab file browser (or mount Google Drive and update `DATA_PATH` in Module 2).
4. Run all cells (`Runtime > Run all`).

### Option 2 — Local Jupyter
```bash
git clone https://github.com/NurMithu/Zephyr_Retail_Churn_CLV_Analysis.git
cd Zephyr_Retail_Churn_CLV_Analysis
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/Zephyr_Retail_Churn_CLV_Analysis.ipynb
```
Run all cells top to bottom — no manual edits are required beyond confirming the dataset path in Module 2 if you relocate the CSV.

## Tech Stack

`pandas` · `numpy` · `matplotlib` · `seaborn` · `scipy` · `statsmodels` · `scikit-learn` · `Jupyter`

## Decision Implications & Validation Priorities

The analysis suggests several questions a retention team could investigate. These are hypotheses for further validation, not tested interventions or deployment instructions:

- **Review churn alerts with customer context.** At the reported 0.5 threshold, precision is 0.11, so most flagged customers are not churn cases in the holdout. A team would need to assess alert volume, review capacity and the cost of false positives before choosing an operating threshold.
- **Investigate service friction.** Customer-service contacts are among the stronger recorded predictors. Review the nature and timing of those contacts before deciding whether a follow-up process is appropriate; the association does not establish that contacts cause churn.
- **Examine early-tenure patterns.** Tenure is associated with churn and historical spend in this dataset. Cohort analysis on a documented, representative customer population would be needed before designing a first-year retention programme.
- **Evaluate customer value cautiously.** The spend model explains part of the variation in historical spend (R² 0.455). Total spend is a historical proxy, not a forward-looking CLV forecast or a measure of incremental value.

Before operational use, validate the data source and definitions, test the model on a genuinely independent and representative period, assess calibration and threshold performance, and run controlled experiments to measure whether any retention action creates incremental benefit.

## Limitations & Future Work

- Logistic/Linear Regression assume linear relationships; non-linear model classes (gradient boosting, random forests) are natural next candidates and are noted as future work in the notebook.
- The dataset does not include marketing-exposure, product-usage, or macroeconomic variables that likely also influence churn and spend.
- This analysis is observational; a controlled A/B test is recommended before rolling out retention interventions at scale.
- Models should be retrained periodically to account for concept drift in customer behavior.

## License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center"><i>Built as an end-to-end portfolio case study — from data-quality assessment to evaluated baseline models and documented business hypotheses.</i></p>
