# Home Credit Default Risk — Final Competition Solution

End-to-end machine learning pipeline developed for the **Global Competence Initiative (GCI World 2026 September)** data science competition, organized by the **Matsuo-Iwasawa Laboratory, The University of Tokyo**.

The objective is to predict loan default probabilities (`TARGET`) for credit applicants, evaluated using **ROC-AUC**.

---

## Methodology & Pipeline Architecture

To ensure reliable generalization and prevent data leakage, all transformations and aggregations were strictly fitted on the training splits:

1. **Exploratory Data Analysis & Structural Cleaning**
   - Analyzed linear correlations across `171,202` training records and `61,500` test records (`34` raw features).
   - Rounded spurious decimal values in day-count columns (`DAYS_REGISTRATION`, `DAYS_LAST_PHONE_CHANGE`) and cast count/day variables to nullable integer (`Int64`) types.
   - Flagged and corrected the `365243` sentinel anomaly in `DAYS_EMPLOYED` (`DAYS_EMPLOYED_ANOM`) so pensioner/unemployed records do not distort employment ratios.
   - Removed `EXT_SOURCE_1` due to >65% missingness.

2. **Leak-Free Imputation & Binning**
   - Treated `OWN_CAR_AGE >= 60` as missing, grouped vehicle ages into decades, and applied One-Hot Encoding aligned between train and test.
   - Created a missingness indicator (`EXT_SOURCE_3_FALTA`) and imputed missing values strictly using training medians and means.

3. **Domain Feature Engineering (13 New Features)**
   - **Debt & Repayment Capacity:** Credit-to-income ratio, annuity-to-income ratio, credit-to-annuity term proxy, credit-to-goods price ratio, and credit-goods difference.
   - **Household Structure:** Income per capita and children-to-family ratio.
   - **Employment Stability:** Employment tenure relative to applicant age (`RATIO_EMPLEO_EDAD`).
   - **External Credit Score Interactions:** Mean and product combinations of `EXT_SOURCE_2` and `EXT_SOURCE_3`.
   - **Credit Bureau Inquiry Behavior:** Total bureau inquiries, recent inquiry spike ratio (`BUREAU_PICO_RECIENTE`), and urgent inquiry flag (`BUREAU_CONSULTA_URGENTE`).

4. **Categorical Encoding & Validation**
   - Applied Label Encoding for contract type, frequency (Count) Encoding fitted exclusively on `train` for high-cardinality `ORGANIZATION_TYPE`, and One-Hot Encoding for remaining categorical columns (yielding `86` numerical features).
   - Validated using a **stratified 80/20 holdout split** combined with **5-fold Stratified Cross-Validation** and Bayesian hyperparameter optimization (**Optuna**).

---

## Model Performance (ROC-AUC)

| Model | 5-Fold CV ROC-AUC (80% Train) | Holdout ROC-AUC (20% Valid) |
| :--- | :---: | :---: |
| **Tuned LightGBM** | `0.75749` | `0.75671` |
| **Tuned XGBoost (`hist`)** | `0.75721` | `0.75585` |
| **Optimal Weighted Ensemble (`0.83 LGBM + 0.17 XGB`)** | — | **`0.75676`** |

After holdout verification, both tuned gradient-boosted models were retrained across **100% of the training data** using 5-fold Stratified CV to generate the final test probability predictions.

---

## Repository Contents

- `home_credit_final_submission.ipynb` — Complete Jupyter Notebook with EDA, preprocessing, feature engineering, Optuna-tuned validation, and ensemble training.
- `README.md` — Project documentation and summary of results.

> **Data Note:** Raw competition datasets (`train.csv`, `test.csv`) are provided exclusively to course participants by Matsuo-Iwasawa Lab (The University of Tokyo) and are excluded from this repository in accordance with program guidelines.

---

**Author:** Candela Pontelli  
**Program:** GCI World 2026 September — Matsuo-Iwasawa Laboratory, The University of Tokyo
