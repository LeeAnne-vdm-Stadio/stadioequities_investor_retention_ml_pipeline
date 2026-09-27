
---

### `FeatureEngineering.MD`

```markdown
# Feature Engineering – Part B

This document describes the feature engineering applied to the dataset.

---

## Related code files

- `Experimental_Setup/Data_Preprocessing.py`
- (If separate) `Experimental_Setup/Feature_Engineering.py`

---

## Engineered features

**Function:** `engineered_features(df)` (called inside both preprocessing functions)

Typical engineered features include:

- **Binned features:**
  - `CreditScoreBins` – groups credit scores into discrete risk bands.
  - `AgeBins` – groups ages into categories (e.g. young, middle, senior).
  - `TenureBins` – groups tenure into categories (e.g. short, medium, long).

These bins are later one-hot encoded in:

- `preprocessing_df_LR`
- `preprocessing_df_XGB`

---

## Rationale

- Binning continuous variables helps capture non-linear relationships.
- XGBoost can exploit both raw numeric features and binned categories.
- Logistic Regression benefits from interpretable categorical splits.

---

## How to use

Feature engineering is applied automatically when you call:

```python
preprocessing_df_LR(df)
preprocessing_df_XGB(df)
