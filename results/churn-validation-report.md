# Customer Churn Model Validation Report

**Execution:** GitHub Actions, successful run [#47623389678](https://github.com/nur-alam-analytics/Zephyr_Retail_Churn_CLV_Analysis/actions/runs/47623389678)  
**Source commit:** `44479d856372c485d0a66ff4417cae3c646d4ad4`  
**Dataset:** 5,000 records after duplicate removal; 218 recorded churn labels (4.35%)  
**Split:** stratified 80/20; 4,000 training records and 1,000 untouched holdout records  
**Random state:** 42

## Executive result

The class-weighted Logistic Regression model was selected over a class-weighted Random Forest challenger using five-fold cross-validated average precision on training records only.

On the untouched holdout, the selected model achieved **0.784 ROC-AUC** and **0.283 average precision**, against a holdout churn prevalence of **4.4%**.

At a fixed top-decile review capacity, the highest-scored 10% contained **20.0% churn cases**, captured **45.5% of all holdout churn cases**, and delivered **4.55× lift** over the holdout prevalence.

## Model comparison

| Model | Mean CV ROC-AUC | SD | Mean CV average precision | SD |
|---|---:|---:|---:|---:|
| Logistic Regression (class-weighted) | 0.8105 | 0.0243 | 0.2554 | 0.0497 |
| Random Forest (class-weighted) | 0.7952 | 0.0252 | 0.1865 | 0.0258 |

Model selection used training-fold average precision. The holdout was not used to select the model.

## Untouched holdout results

| Metric | Result |
|---|---:|
| ROC-AUC | **0.7843** |
| Average precision | **0.2831** |
| Holdout churn prevalence | 4.40% |
| Precision at training-selected threshold | 23.26% |
| Recall at training-selected threshold | 45.45% |
| F1 at training-selected threshold | 0.3077 |
| Balanced accuracy | 0.6928 |
| Holdout alert rate at selected threshold | 8.60% |
| Precision in highest-scored 10% | **20.00%** |
| Churn cases captured in highest-scored 10% | **45.45%** |
| Lift in highest-scored 10% vs. prevalence | **4.55×** |

The review threshold (0.7199) was selected from out-of-fold training scores to represent an illustrative 10% review-capacity scenario. The actual holdout alert rate was 8.6%; the top-decile ranking metrics separately evaluate exactly the highest-scored 10% of holdout records.

## Validation safeguards

- The modeling frame is rebuilt from de-duplicated raw records.
- Missing values are not imputed before the train/test split.
- Numeric median imputation, categorical mode imputation, scaling and one-hot encoding are inside the pipeline.
- Every cross-validation fold refits the complete preprocessing-and-model pipeline.
- Model selection and threshold selection use training data only.
- The final holdout is evaluated once after the model and threshold are fixed.

## Interpretation boundaries

This is an exploratory portfolio analysis. The dataset's external source, collection process and usage rights are not documented. It has no event timestamps, prediction date or defined churn horizon. The analysis therefore cannot establish that features were available before churn, demonstrate prospective churn prediction, or support live customer scoring.

The 4.55× lift describes ranking within this dataset only. It is not a retention lift, revenue-saved estimate, causal effect or client outcome. A real deployment would require dated customer records, later-period validation, calibration, drift monitoring and a controlled retention experiment.

`Total_Spend` is historical cumulative spend. The regression module does not estimate forward-looking customer lifetime value.
