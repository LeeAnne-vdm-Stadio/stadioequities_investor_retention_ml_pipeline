### Model 1 Performance

Model 1 which is the logistic regresson model, was performed three times with different hyperparameters to see if improvements could be made.
The code may be found in the 'Model1Performance.py' file in the 'Experimental_Results' folder.

## Related code file

- `Experimental_Results/Model1Performance.py`



## Metrics
All three versions performed the same but version one was the final pick.

The best Logistic Regression version results :

- **Accuracy:** ~0.746  
- **Precision (class 1 – Exited):** ~0.43  
- **Recall (class 1 – Exited):** ~0.73  
- **F1 Score (class 1):** ~0.54  
- **ROC-AUC:** ~0.81  

Confusion matrix:

[[1795  594]
 [ 168  443]]

## How to reproduce

Ensure your dataset is the dataframe being used in the preprocessing function, then run Experimental_Results/Model1Performance.py in the terminal.