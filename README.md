

# ShopSmart E-Commerce Customer Purchase Prediction Using Logistic Regression

An end-to-end machine learning project that predicts whether a ShopSmart customer will complete a purchase (`Purchase = 1`) or not (`Purchase = 0`) using a Scikit-Learn preprocessing and Logistic Regression pipeline trained on **10,000** historical customer records (**2,000**-row test set: `1,296` buyers and `704` non-buyers).

---

## Project Overview

* **Business Goal:** Identify high-intent buyers, target borderline cart browsers with timely interventions, and avoid wasted promotional spend on low-intent visits.
* **Modeling Approach:** End-to-end Scikit-Learn `Pipeline` combining a `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numerical features; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categorical features) with `LogisticRegression`.
* **Decision Threshold & Persona Validation:** Evaluated probability cutoffs (`0.50–0.85`) and validated new-customer scoring across three distinct customer profiles.

---

## Repository Structure

```text
shopsmart-customer-purchase-prediction/
├── README.md
├── data/
│   └── shopsmart_customer_data.csv
├── notebooks/
│   └── shopsmart_purchase_prediction.ipynb
└── visuals/
    └── threshold_tuning_curve.png

 
---
## Model Performance (Test Set: 2,000 Rows)

Evaluated on the held-out test set (`704` `No Purchase (0)`, `1,296` `Purchase (1)`) at the default `0.50` threshold:

| Metric | Score | Interpretation |
| :--- | :---: | :--- |
| **Accuracy** | `0.7030` | Overall classification accuracy (`70.30%`) |
| **Precision** | `0.7262` | Share of predicted buyers (`1`) who actually purchased |
| **Recall** | `0.8696` | Share of actual buyers (`1,296`) captured by the model |
| **F1-Score** | `0.7914` | Harmonic balance of Precision and Recall for `Purchase (1)` |
| **ROC-AUC** | `0.7400` | Moderate-to-good ranking separation between buyers and non-buyers |

### Probability Threshold Tuning (`0.50–0.85`)
* At `0.50`, the model captures **86.96%** of actual buyers (`F1 = 0.7914`) with lower recall on non-buyers (`0.40`), reflecting the dataset's ~`64.8%` buyer base rate.
* Raising the threshold above `0.50` increases **Precision** and reduces false-positive buyer predictions (`FP`), while lowering the threshold captures more borderline shoppers.

![Threshold Tuning Curve](visuals/threshold_tuning_curve.png)