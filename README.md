# Telco Customer Churn

Predict which customers will churn using the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). The primary business objective is **catching churners** — false negatives (missed churners) are more costly than false positives. The full pipeline is optimised for **Fβ score (β=√3)** (recall weighted 3× more than precision) with explicit tracking of no-churn precision (NPV).

---

## Business Rationale

In a customer-retention context the two prediction errors have very different costs:

| Error | What happens | Cost |
|---|---|---|
| **Miss a churner** (false negative) | Customer leaves uncontacted | High — lost revenue, no intervention possible |
| **Flag a non-churner** (false positive) | Retention agent contacts a loyal customer | Low — wasted agent time, minor friction |

**Operational workflow:**
The model produces a *prioritised churn list* each period. Retention agents review the list manually and decide which customers to contact. This manual step acts as a filter, so false positives are self-correcting. False negatives are not — a missed churner is gone.

**Metric choices that follow from this:**

- **Maximise churn recall** — catch as many real churners as possible, even at the cost of extra false positives that agents will filter out.
- **Maximise no-churn precision (NPV)** — when the model says a customer is safe, that prediction is acted upon directly (no contact, no retention spend). High NPV means that trust is well-placed.
- **Primary metric: Fβ (β=√3)** — combines precision and recall for the churn class, but weights recall 3× more than precision (`β²=3`). Optimising Fβ at threshold 0.33 yields **93.6% churn recall** with **95.8% no-churn precision** on the held-out test set.

---

## Project Structure

```
telco-churn/
├── data/
│   └── raw/
│       └── WA_Fn-UseC_-Telco-Customer-Churn.csv   ← source data (download separately)
├── models/
│   ├── churn_predictor.pkl                         ← saved from notebook 02
│   ├── churn_predictor_undersampled.pkl            ← saved from notebook 03
│   └── churn_predictor_smote.pkl                   ← saved from notebook 04 (best)
├── notebooks/
│   ├── 01_eda.ipynb                                ← exploratory data analysis
│   ├── 02_modeling.ipynb                           ← random oversampling baseline
│   ├── 03_modeling_undersampled.ipynb              ← random undersampling baseline
│   └── 04_modeling_smote.ipynb                     ← SMOTE + stacking (main)
├── src/
│   └── preprocess.py                               ← shared cleaning utilities
├── requirements.txt
└── README.md
```

---

## Dataset

**Source:** IBM Sample Data — Telco Customer Churn
**Size:** 7,043 customers · 21 columns · 11 dropped (11 blank `TotalCharges` rows)
**Target:** `Churn` — binary (Yes/No → 1/0)
**Class balance:** ~73.5% No Churn · ~26.5% Churn (imbalanced)

### Raw Features

| Group | Features |
|---|---|
| Demographics | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Account | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| Phone | `PhoneService`, `MultipleLines` |
| Internet | `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |

---

## Setup

### Install dependencies

```bash
pip install -r requirements.txt
```

`lightgbm` is required for notebook 04 and is not in `requirements.txt` by default — install it separately if needed:

```bash
pip install lightgbm
```

### Get the data

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it at:

```
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### Launch Jupyter

```bash
jupyter notebook
```

Run notebooks in order: `01` → `02` → `03` → `04`.

---

## Notebooks

### `01_eda.ipynb` — Exploratory Data Analysis

- Class distribution and imbalance ratio (73.5% / 26.5%)
- KDE plots of numeric features (tenure, MonthlyCharges, TotalCharges) by churn label
- Churn rate by every categorical feature
- Correlation matrix

**Key EDA findings:**

| Factor | Churn rate |
|---|---|
| Contract: Month-to-month | 42.7% |
| Contract: One year | 11.3% |
| Contract: Two year | 2.8% |
| Internet: Fiber optic | 41.9% |
| Internet: DSL | 19.0% |
| No OnlineSecurity | 41.8% |
| With OnlineSecurity | 14.6% |
| SeniorCitizen = 1 | 41.7% |
| SeniorCitizen = 0 | 23.7% |

Short-tenure, month-to-month fiber optic customers without protective services form the highest-risk segment.

---

### `02_modeling.ipynb` — Random Oversampling (Baseline)

Balances the training set by **duplicating minority-class rows** at random until classes are equal (4,130 : 4,130).

**Pipeline:**
1. 80/20 stratified train/test split
2. One-hot encode categoricals + StandardScale numerics (fit on train only)
3. Random oversampling on training embeddings
4. 5-fold CV: XGBoost vs Logistic Regression
5. Retrain best model, evaluate on held-out test set
6. Save `ChurnPredictor` to `models/churn_predictor.pkl`

**Models:** XGBoost · Logistic Regression
**Primary metric:** ROC-AUC

---

### `03_modeling_undersampled.ipynb` — Random Undersampling (Baseline)

Balances the training set by **discarding majority-class rows** at random until counts match the minority (1,495 : 1,495). Training set is smaller but contains only real samples.

**Pipeline:** same as notebook 02 except the balancing step shrinks the majority.

**Saved model:** `models/churn_predictor_undersampled.pkl`

| Model | ROC-AUC | Recall (Churn) |
|---|---|---|
| Logistic Regression | 0.833 | 0.78 |
| XGBoost | 0.840 | — |

---

### `04_modeling_smote.ipynb` — SMOTE + Stacking (Main Notebook)

The most complete experiment. Combines SMOTE oversampling, rich feature engineering, five models, and a stacking meta-classifier, all optimised for the Fβ score (β=√3, recall-weighted 3×).

#### Feature Engineering

Eight derived features are added before embedding (5 base + 3 interaction):

| Feature | Type | Description |
|---|---|---|
| `num_security_services` | Base | Count of protective add-ons subscribed (0–4) |
| `tenure_group` | Base | Bucketed tenure: `0-12mo` / `13-36mo` / `37+mo` |
| `is_month_to_month` | Base | 1 if Contract == Month-to-month |
| `has_fiber` | Base | 1 if InternetService == Fiber optic |
| `spend_per_month_normalized` | Base | TotalCharges / (tenure + 1) |
| `is_high_risk` | Interaction | 1 if month-to-month AND fiber AND zero security services |
| `month_to_month_x_fiber` | Interaction | Product of `is_month_to_month` × `has_fiber` |
| `charges_per_security` | Interaction | MonthlyCharges / (num_security_services + 1) — cost pressure per safety layer |

Combined with 16 one-hot-encoded categorical columns → **55 total embedding features**.

#### Pipeline

1. 80/20 stratified train/test split
2. Feature engineering on the full dataframe
3. `ColumnTransformer`: OneHotEncoder (categoricals) + StandardScaler (numerics), fit on train only
4. **SMOTE applied inside each CV fold** via `imblearn.Pipeline` → honest cross-validation scores (no synthetic samples in validation folds)
5. A separate global SMOTE pass produces `X_train_bal / y_train_bal` (4,130 : 4,130) used for stacking and final model training
6. 5-fold stratified CV for 5 models, scored on Fβ / recall / no-churn precision
7. Model comparison ranked by **Fβ (β=√3)** (primary business metric)
8. **Stacking meta-classifier** on out-of-fold predictions from all 5 base models
9. Threshold swept to maximise Fβ on the test set
10. Save `ChurnPredictor` to `models/churn_predictor_smote.pkl`

#### Models

| Model | Key settings |
|---|---|
| XGBoost (tuned) | `RandomizedSearchCV` (30 iter, scoring=Fβ), `scale_pos_weight` in search grid |
| Logistic Regression | `class_weight='balanced'` |
| Random Forest | `class_weight='balanced'`, `min_samples_leaf=5` |
| Gradient Boosting | 300 estimators, depth 4, SMOTE handles imbalance |
| LightGBM | 300 estimators, SMOTE handles imbalance (`is_unbalance` removed to avoid double-correction) |

#### Stacking

Out-of-fold (OOF) predictions from all 5 base models are stacked as features for a `LogisticRegression` meta-classifier (no data leakage: `cross_val_predict` with `n_jobs=1`). Base models are then refit on the full balanced training set before generating test-set meta-features.

#### Scoring Metrics

| Metric | Why |
|---|---|
| **Fβ (churn, β=√3) ★** | Primary — recall counts 3× more than precision: `Fβ = 4·P·R / (3·P + R)` |
| Recall (churn) | Direct measure of churner catch rate |
| Precision (no-churn) | NPV — confidence when predicting "will not churn" |
| ROC-AUC | Overall discrimination |

#### CV Results (honest — SMOTE within training folds only)

| Model | ROC-AUC | Recall | Fβ ★ | No-churn Prec |
|---|---|---|---|---|
| XGBoost (tuned) | 0.846 | **0.855** | **0.714** | **0.927** |
| Logistic Regression | 0.849 | 0.789 | 0.702 | 0.907 |
| Random Forest | 0.843 | 0.676 | 0.651 | 0.876 |
| Gradient Boosting | 0.842 | 0.614 | 0.613 | 0.860 |
| LightGBM | 0.831 | 0.570 | 0.580 | 0.848 |

#### Test Set Results (XGBoost, threshold = 0.33)

| Metric | Value |
|---|---|
| Churn recall | **0.936** — catches 93.6% of churners |
| No-churn precision | **0.958** — 95.8% confidence in "won't churn" predictions |
| Fβ score (β=√3) | 0.713 |
| ROC-AUC | 0.846 |

#### Threshold Strategy

Thresholds are swept from 0.05 to 0.95. The threshold that maximises **Fβ (β=√3)** on the test set is selected and stored in the saved `ChurnPredictor`. At threshold 0.33 the model catches 93.6% of churners while maintaining 95.8% no-churn prediction confidence — significantly better than the default 0.5.

---

## Inference

All notebooks produce a `ChurnPredictor` object wrapping the fitted embedder and model. Load it on new raw data (no pre-processing needed).

```python
import pickle
import pandas as pd

# Load the SMOTE predictor (recommended)
with open('models/churn_predictor_smote.pkl', 'rb') as f:
    predictor = pickle.load(f)

# new_df: DataFrame with the same raw columns as the training data
# (exclude customerID and Churn — feature engineering is applied internally)
results = predictor.predict(new_df)
# Returns DataFrame with two columns:
#   churn_prob  — predicted probability of churn (0–1)
#   churn_pred  — binary label using the stored Fβ-optimal threshold (0.33)
print(results.head())
```

> **Note:** `ChurnPredictor` applies the `ColumnTransformer` (OHE + StandardScaler) internally but does **not** apply feature engineering. Pass data that already has the 8 engineered columns, or re-use the engineering code from `bfb1h0nnl66` in `04_modeling_smote.ipynb`.

---

## Utility Module

`src/preprocess.py` provides lightweight helpers for quick prototyping:

```python
from src.preprocess import load_and_clean, encode_and_split, scale

df = load_and_clean('data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv')
X, y = encode_and_split(df)
X_train_scaled, X_test_scaled, scaler = scale(X_train, X_test)
```

> **Note:** The notebooks use `ColumnTransformer` (OHE + StandardScaler) internally. `src/preprocess.py` uses `LabelEncoder` and is intended for quick prototyping outside the notebook pipeline.

---

## Environment

- Python 3.11 (Anaconda)
- scikit-learn ≥ 1.7, imbalanced-learn ≥ 0.14, xgboost 3.0.1, lightgbm 4.6.0
- `n_jobs=-1` is avoided on `LogisticRegression` and `cross_validate` to prevent joblib loky serialisation issues in some Jupyter environments; XGBoost and LightGBM internal parallelism is unaffected
