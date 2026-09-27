
---

### `Model1.MD` (Logistic Regression)

```markdown
# Model 1 – Logistic Regression

This document describes Model 1, a Logistic Regression classifier for investor churn.

---

## Related code files

- `Models/Model_1.py`
- `Experimental_Setup/Data_Preprocessing.py`
- `Experimental_Results/Model1Performance.py`

---

## Model 1 details

### Technique

- **Model type:** Binary Logistic Regression
- **Library:** `sklearn.linear_model.LogisticRegression`

### Hyperparameters (best version)

In `train_logistic_regression()`:

- `max_iter = 2000`
- `solver = "lbfgs"` (or `liblinear` for the stable version)
- `class_weight = "balanced"`  
  - Addresses class imbalance between exited vs non-exited investors.

Input data:

- Uses `preprocessing_df_LR(df)`:
  - Encoded categorical variables.
  - Standard scaled numeric features.
  - Engineered bins (one-hot encoded).

---

## Training and inference

**Training function:**

```python
def train_logistic_regression():
    df = load_data()
    df = cleaning(df)
    X_train, X_test, y_train, y_test = preprocessing_df_LR(df)

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs"
    )

    model.fit(X_train, y_train)
    return model
