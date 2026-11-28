# ShopSmart E-Commerce Customer Purchase Prediction Using Logistic Regression

An end-to-end machine learning project that predicts whether a ShopSmart e-commerce customer will complete a purchase (`Purchase = 1`) or abandon without purchasing (`Purchase = 0`). Built with a reproducible Scikit-Learn preprocessing and Logistic Regression pipeline trained on **10,000** historical customer records and evaluated on a **2,000**-row held-out test set (`1,296` buyers and `704` non-buyers).

---

## 1. Project Context & Business Objective

* **Problem Statement:** E-commerce teams often spend promotional discounts uniformly across all visitors—wasting margin on shoppers who would buy anyway or visitors with near-zero intent, while missing borderline cart browsers who need a targeted nudge.
* **Project Goal:** Predict customer purchase outcomes (`0` = No Purchase, `1` = Purchase) and calibrated purchase probabilities (`predict_proba`) from session behavior, cart metrics, customer demographics, and membership tier.
* **Key Deliverables:**
  * Clean preprocessing and Logistic Regression pipeline (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`, `LogisticRegression`).
  * Test-set evaluation at the default `0.50` cutoff plus probability threshold sweep (`0.50–0.85`).
  * Feature coefficient and odds-ratio analysis to explain purchase drivers.
  * Live persona scoring across high-intent, borderline, and low-intent customer profiles.

---

## 2. Repository Structure

```text
shopsmart-customer-purchase-prediction/
├── README.md
├── data/
│   └── shopsmart_customer_data.csv
├── notebooks/
│   └── shopsmart_purchase_prediction.ipynb
└── visuals/
    └── threshold_tuning_curve.png
```

---

## 3. Dataset & Modeling Pipeline

* **Dataset (`data/shopsmart_customer_data.csv`):** `10,000` customer session records split into `8,000` training rows and `2,000` test rows (`704` class `0` non-buyers, `1,296` class `1` buyers; ~`64.8%` positive purchase rate).
* **Preprocessing (`ColumnTransformer`):**
  * **Numerical Features:** Missing values imputed with median (`SimpleImputer`) followed by z-score scaling (`StandardScaler`) so coefficient magnitudes are directly comparable.
  * **Categorical Features:** Missing values imputed with most frequent category (`SimpleImputer`) followed by `OneHotEncoder(handle_unknown="ignore")` across valid categories (`Membership_Type`: `New`, `Premium`, `Regular`; `Payment_Method`: `Cash on Delivery`, `Credit Card`, `Debit Card`, `UPI`, `Wallet`; `Traffic_Source`: `Email`, `Organic`, `Paid Ads`, `Referral`, `Social Media`).
* **Classifier:** `LogisticRegression` fitted inside a single Scikit-Learn `Pipeline` to prevent data leakage between train and test splits.

---

## 4. Model Performance (Test Set: 2,000 Rows)

Evaluated on the held-out test set (`704` `No Purchase (0)`, `1,296` `Purchase (1)`) at the default `0.50` classification threshold:

| Metric | Score | Interpretation |
| :--- | :---: | :--- |
| **Accuracy** | `0.7030` | Overall classification accuracy (`70.30%`) across all `2,000` test customers |
| **Precision** | `0.7262` | Share of predicted buyers (`1`) who actually completed a purchase |
| **Recall** | `0.8696` | Share of actual buyers (`1,296`) successfully captured by the model |
| **F1-Score** | `0.7914` | Harmonic mean of Precision and Recall for the `Purchase (1)` class |
| **ROC-AUC** | `0.7400` | Moderate-to-strong ranking separation between buyers and non-buyers |

### Probability Threshold Tuning (`0.50–0.85`)
* **Default `0.50` Cutoff Behavior:** Captures **86.96%** of actual buyers (`F1 = 0.7914`) while yielding lower recall on non-buyers (`0.40`), reflecting the dataset's ~`64.8%` buyer base rate.
* **Precision vs. Recall Trade-Off:** Increasing the probability threshold above `0.50` improves **Precision** and reduces false-positive (`FP`) buyer predictions when outreach or discount costs are high; lowering the cutoff below `0.50` captures more borderline cart browsers when maximizing conversion volume (`Recall`) is prioritized.

![Threshold Tuning Curve](visuals/threshold_tuning_curve.png)

---

## 5. Key Feature Drivers & Odds Ratios

Odds ratios (`exp(coefficient)`) quantify how a one-standard-deviation increase (for numerical features) or category membership (relative to the omitted baseline category) multiplies the odds of purchase:

### Top Positive Purchase Drivers (`Odds Ratio > 1.0`)

| Feature | Coefficient | Odds Ratio | Business Interpretation |
| :--- | :---: | :---: | :--- |
| `Cart_Items` | `+0.5770` | `1.7807` | Adding more items to the cart increases purchase odds by ~`78.1%` per SD |
| `Membership_Type_Premium` | `+0.5412` | `1.7181` | Premium members convert at ~`71.8%` higher odds than the baseline tier |
| `Cart_Value_INR` | `+0.4115` | `1.5091` | Higher cart value increases purchase odds by ~`50.9%` per SD |
| `Session_Duration_Min` | `+0.2740` | `1.3153` | Longer active sessions increase purchase odds by ~`31.5%` per SD |
| `Pages_Viewed` | `+0.2619` | `1.2995` | Deeper browsing across pages increases purchase odds by ~`30.0%` per SD |

### Top Negative Purchase Drivers (`Odds Ratio < 1.0`, Relative to Omitted Reference)

| Feature | Coefficient | Odds Ratio | Business Interpretation |
| :--- | :---: | :---: | :--- |
| `Device_Type_Mobile` | `-0.2193` | `0.8031` | Lower conversion odds relative to the omitted reference device category |
| `Traffic_Source_Paid Ads` | `-0.2507` | `0.7782` | Lower conversion odds relative to the omitted reference traffic channel |
| `Traffic_Source_Organic` | `-0.3233` | `0.7237` | Lower conversion odds relative to the omitted reference traffic channel |
| `Traffic_Source_Referral` | `-0.3257` | `0.7220` | Lower conversion odds relative to the omitted reference traffic channel |
| `Traffic_Source_Social Media` | `-0.3424` | `0.7100` | Lower conversion odds relative to the omitted reference traffic channel |

---

## 6. Sample Customer Profile Scoring

Using the fitted pipeline (`predict_proba`) on three representative customer personas with exact training category labels:

| Customer Profile | Cart Items | Cart Value (INR) | Membership | Payment Method | Purchase Probability | Prediction (`0.50`) | Recommended Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. High-Intent Buyer** | `4` | `4800.0` | `Premium` | `UPI` | `99.73%` (`0.9973`) | `1` (Purchase) | Fast-track checkout & cross-sell (no discount needed) |
| **2. Borderline Cart Browser** | `1` | `1450.0` | `Regular` | `Debit Card` | `37.79%` (`0.3779`) | `0` (No Purchase) | Trigger cart reminder or free-shipping threshold nudge |
| **3. Low-Intent Visitor** | `0` | `0.0` | `New` | `Cash on Delivery` | `1.59%` (`0.0159`) | `0` (No Purchase) | Light brand nurture only; avoid costly coupon spend |

---

## 7. Business Recommendations for ShopSmart

1. **Incentivize Multi-Item Carts:** Because `Cart_Items` (`OR = 1.7807`) and `Cart_Value_INR` (`OR = 1.5091`) are the strongest behavioral drivers, display dynamic free-shipping progress bars and bundle recommendations inside the cart drawer.
2. **Accelerate Premium Membership Upgrades:** With `Membership_Type_Premium` (`OR = 1.7181`) strongly lifting conversion odds, offer one-click trial upgrades or loyalty points during checkout for `Regular` and `New` shoppers.
3. **Reduce Mobile & Paid/Social Checkout Friction:** Audit mobile checkout load times, form steps, and payment autofill (`UPI` / cards), and align landing pages for `Social Media`, `Referral`, `Organic`, and `Paid Ads` visitors.
4. **Align Probability Cutoffs with Campaign Margin:** Use stricter thresholds (`0.60+`) for high-cost promotional coupons (`FP` reduction) and lower thresholds (`0.35–0.40`) for low-cost automated cart reminders so borderline browsers (`37.79%` profile) are recovered.

---

## 8. How to Run Locally

1. **Clone the repository:**
   ```bash
  git clone [https://github.com/parthkhanna121000/shopsmart-customer-purchase-prediction.git](https://github.com/parthkhanna121000/shopsmart-customer-purchase-prediction.git)
   ```
2. **Install dependencies:**
   ```bash
   pip install pandas numpy scikit-learn matplotlib jupyter
   ```
3. **Run the notebook:**
   Launch Jupyter Notebook or JupyterLab and open `notebooks/shopsmart_purchase_prediction.ipynb`. All data reads (`data/shopsmart_customer_data.csv`) and chart exports (`visuals/threshold_tuning_curve.png`) use relative paths.