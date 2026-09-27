
---

### `Model2Performance.MD` (Part C – Model 2)

```markdown
# Model 2 Performance – XGBoost

This document presents the performance of Model 2 on the Part A dataset.

---

## Related code file

- `Experimental_Results/Model2Performance.py`

---

## Metrics

Using the best XGBoost version (`train_xgboost2()`):

- **Accuracy:** (e.g.) ~0.825  
- **Precision (class 1 – Exited):** ~0.55  
- **Recall (class 1 – Exited):** ~0.72  
- **F1 Score (class 1):** ~0.63  
- **ROC-AUC:** ~0.87  

(Use your actual printed values.)

XGBoost shows:

- Higher overall accuracy.
- Better balance between precision and recall.
- Higher ROC-AUC, indicating stronger ranking ability.

---

## How to reproduce

From the project root:

```bash
python Experimental_Results/Model2Performance.py
