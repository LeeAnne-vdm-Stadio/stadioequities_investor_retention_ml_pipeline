### Comparison

# Model Comparison – Logistic Regression vs XGBoost

This document compares the best versions of Model 1 and Model 2 using metrics suitable for classifiaction models. The code for the metrics may be found in the 
'Comparison.py' file in the 'Statistical_Helper_and_Comparison_Scripts' folder. The accompanying visualisations were created in the 'Visualisation_Scripts/Visual_Results.py' in the 'Visualisation_Scripts' folder, which also has all the visuals saved as png files.

## Related code file

- `Statistical_Helper_and_Comparison_Scripts/Comparison.py`

---

## Compared models

- **Model 1:** Best Logistic Regression (`train_logistic_regression`)  
- **Model 2:** Best XGBoost (`train_xgboost2`)

Both models are evaluated on the same test set (30% hold-out, stratified).

## Summary of metrics

Example:

![alt text](image.png)

## Interpretation

- XGBoost outperforms Logistic Regression across:
  - Accuracy
  - F1 Score
  - ROC-AUC
- Logistic Regression provides a simpler, more interpretable baseline.
- XGBoost captures non-linear relationships and interactions better, making it more suitable for investor churn prediction.


## How to reproduce
Run the Comparison.py script in the terminal.

** Note: If only one model is chosen, then just run that model's function and comment out the other function in the function call at the bottom**