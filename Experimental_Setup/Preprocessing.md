### Preprocessing ReadME 


# Preprocessing – Part B

This document describes the data preprocessing pipeline used for both models.

---

## Related code files

Experimental_Setup/Data_Preprocessing.py

---

## Preprocessing techniques

### 1. Loading and cleaning

**File:** `Experimental_Setup/Data_Preprocessing.py`  
**Functions:**

- `load_data()`  
  - Loads the public churn dataset described in Part A.
- `cleaning(df)`  
  - Handles missing values (e.g. dropping or imputing).
  - Ensures correct data types.
  - Removes obvious data quality issues.

### 2. Preprocessing for Model 1 (Logistic Regression)

**Function:** `preprocessing_df_LR(df)`

Main steps:

- **Binary encoding:**
  - `Gender` → `Male = 1`, `Female = 0`.
- **One-hot encoding:**
  - `Geography` → dummy variables with `drop_first=True`.
- **Feature engineering:**
  - Calls `engineered_features(df)` to add binned features:
    - `CreditScoreBins`
    - `AgeBins`
    - `TenureBins`
- **Encoding engineered bins:**
  - One-hot encodes `CreditScoreBins`, `AgeBins`, `TenureBins` (if present).
- **Scaling:**
  - `StandardScaler` applied to:
    - `CreditScore`, `Age`, `Tenure`, `Balance`, `EstimatedSalary`.
- **Train–test split:**
  - `train_test_split` with:
    - `test_size=0.3`
    - `random_state=42`
    - `stratify=y`

Returns:

```python
X_train, X_test, y_train, y_test
