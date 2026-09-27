
---

### `Comparison.MD` (Part C – Model comparison)

```markdown
# Model Comparison – Logistic Regression vs XGBoost

This document compares the best versions of Model 1 and Model 2.

---

## Related code file

- `Statistical_Helper_and_Comparison_Scripts/Comparison.py`

---

## Compared models

- **Model 1:** Best Logistic Regression (`train_logistic_regression`)  
- **Model 2:** Best XGBoost (`train_xgboost2`)

Both models are evaluated on the same test set (30% hold-out, stratified).

---

## Summary of metrics

Example (replace with actual output from `Comparison.py`):

| Model                   | Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC |
|-------------------------|----------|---------------|------------|--------|---------|
| Best Logistic Regression| 0.746    | 0.427         | 0.725      | 0.538  | 0.808   |
| Best XGBoost            | 0.825    | 0.554         | 0.717      | 0.625  | 0.868   |

---

## Interpretation

- XGBoost outperforms Logistic Regression across:
  - Accuracy
  - F1 Score
  - ROC-AUC
- Logistic Regression provides a simpler, more interpretable baseline.
- XGBoost captures non-linear relationships and interactions better, making it more suitable for investor churn prediction.

---

## How to reproduce

From the project root:

```bash
python Statistical_Helper_and_Comparison_Scripts/Comparison.py
