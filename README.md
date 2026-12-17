# bank-deposit-classification
Binary classification on bank.csv using Logistic Regression and Naive Bayes

# Bank Deposit Classification (`bank.csv`)

## 1. Introduction

The objective of this project is to predict whether a bank client subscribes to a term deposit (`deposit`: `yes` or `no`) using client demographic and marketing campaign attributes from `bank.csv`. Two models—**Logistic Regression** and **Gaussian Naive Bayes (`GaussianNB`)**—are trained and evaluated on the same split for direct comparison.

## 2. Dataset Description + Observations

* **Dimensions:** The dataset (`bank.csv`) contains **11,162** rows and **17** columns (16 features plus the target column `deposit`).
* **Data Types & Missingness:** There are **0** explicit `NaN` values across all columns, though several categorical columns contain `'unknown'` entries (such as `contact`, `poutcome`, and `education`), `pdays` uses `-1` when a client was not previously contacted, and `balance` includes zero and negative values.
* **Target Balance:** The target variable `deposit` is moderately balanced, consisting of **5,873** `'no'` records and **5,289** `'yes'` records.

## 3. Model Building Steps

* Split features (`X`) and binary target (`y`, mapping `'yes'` to `1` and `'no'` to `0`).
* Partitioned the dataset into **80%** training and **20%** testing sets using `train_test_split` with `stratify=y` to keep class ratios consistent.
* Applied preprocessing inside a `Pipeline` with `ColumnTransformer` (`StandardScaler` on numerical features and `OneHotEncoder(handle_unknown='ignore')` on categorical features) fitted only on training data to avoid **Data Leakage**.
* Trained both **Logistic Regression** and **Gaussian Naive Bayes (`GaussianNB`)** on the training split and evaluated predictions on the test split.

## 4. Evaluation Results and Performance Metrics

* **Logistic Regression Accuracy:** **~0.826** (`82.6%`) on the test set (`2,233` samples).
* **Naive Bayes Accuracy:** **~0.720** (`72.0%`) on the test set.
* **Logistic Regression Classification Report:**
  * Class `0` (`no`): Precision = `0.82`, Recall = `0.85`, F1-score = `0.84` (support = `1,175`).
  * Class `1` (`yes`): Precision = `0.83`, Recall = `0.80`, F1-score = `0.81` (support = `1,058`).
  * Overall / Macro / Weighted average: `~0.83`.

## 5. Conclusion and Notes

* **Logistic Regression** outperformed **Naive Bayes** by roughly **10.6 percentage points** (`82.6%` vs. `72.0%`). `GaussianNB` relies on conditional independence and Gaussian feature assumptions, which are violated by correlated attributes, one-hot encoded indicators, and special values like `'unknown'` and `pdays = -1`.
* **Next Steps:** Tune model regularization/hyperparameters, examine feature behavior (including call `duration` and `'unknown'` categories), and check additional metrics like `ROC-AUC`.

