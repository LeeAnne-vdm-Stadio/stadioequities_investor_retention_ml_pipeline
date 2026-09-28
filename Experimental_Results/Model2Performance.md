### Model 2 Performance

# Model 2 Performance – XGBoost

The performance and code of the XGBoost models can be found in the 'Model2Performance.py' file,
under the 'Experimental_Results' folder.

## Related code file

- `Experimental_Results/Model2Performance.py`

## Metrics
Two versions were trained but version 2 was the better performer.
The best XGBoost version results:

- **Accuracy:** ~0.825  
- **Precision (class 1 – Exited):** ~0.55  
- **Recall (class 1 – Exited):** ~0.72  
- **F1 Score (class 1):** ~0.63  
- **ROC-AUC:** ~0.87  

XGBoost shows:

- Higher overall accuracy.
- Better balance between precision and recall.
- Higher ROC-AUC, indicating stronger ranking ability.

## How to reproduce

Run the Experimental_Results/Model2Performance.py file in the terminal.
