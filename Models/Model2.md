
---

### `Model2.MD` (XGBoost)

```markdown
# Model 2 – XGBoost

This document describes Model 2, an XGBoost classifier for investor churn.

---

## Related code files

- `Models/Model_2.py`
- `Experimental_Setup/Data_Preprocessing.py`
- `Experimental_Results/Model2Performance.py`

---

## Model 2 details

### Technique

- **Model type:** Gradient Boosted Trees (XGBoost)
- **Library:** `xgboost.XGBClassifier` (or similar)

### Hyperparameters (best version – `train_xgboost2()`)

Typical configuration (adapt to your actual code):

- `n_estimators` – number of trees.
- `max_depth` – tree depth.
- `learning_rate` – step size.
- `subsample`, `colsample_bytree` – sampling ratios.
- `scale_pos_weight` – to handle class imbalance.
- `objective = "binary:logistic"`.

Input data:

- Uses `preprocessing_df_XGB(df)`:
  - Encoded categorical variables.
  - Standard scaled numeric features.
  - Robust scaled skewed features (`Balance_scaled`, `EstimatedSalary_scaled`).
  - Engineered bins (one-hot encoded).

---

## Training and inference

**Training function (conceptual):**

```python
def train_xgboost2():
    df = load_data()
    df = cleaning(df)
    X_train, X_test, y_train, y_test = preprocessing_df_XGB(df)

    model2 = XGBClassifier(
        # hyperparameters as defined in Model_2.py
    )

    model2.fit(X_train, y_train)
    return model2
