### Preprocessing

This document describes the data preprocessing pipeline used for both models in the related code file 'Data_Preprocessing.py'in the 'Experimental Setup' folder.

## Related code files

- `Experimental_Setup/Data_Preprocessing.py`

## Preprocessing techniques

### 1. Loading and cleaning

**File:** `Experimental_Setup/Data_Preprocessing.py`  
**Functions:**

- `load_data()`  
  - Loads the public churn dataset from the literature review.
- `cleaning(df)`  
  - Handles missing values .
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

### 3. Preprocessing for Model 2 (XGBoost)

**Function:** `preprocessing_df_XGB(df)`

The same main steps as Model 1 was used, but both a standard scaler and robust scaler were used. 
Standard scaler was for normalisation but Robust scaler was used to deal with the multiple outliers in the unbalanced dataset.

### How to reproduce:
Replace the dataset in ' dataset = "Own file" '
Run file by running Data_Preprocessing.py in the terminal.
** Note: If only one model is chosen, then just run that function and comment out the other function in the function call at the bottom**