### Model 2 (XGBoost)

XGBoost is a tree based model which utilises dozens of learner tree's to create a more flexible model for complicated classification problems. 
This model may perform better on large datasets and where many features are present like in the public datasets used in this project. 
The related code to build the model may be found in the 'Model_2.py' file under the 'Models' folder.

## Related code files

- `Models/Model_2.py`
- `Experimental_Setup/Data_Preprocessing.py`
- `Experimental_Results/Model2Performance.py`

## Model 2 details

### Technique

- **Model type:** Gradient Boosted Trees (XGBoost)
- **Library:** `xgboost.XGBClassifier` (or similar)

### Hyperparameters (best version – `train_xgboost2()`)

Typical configuration:

- `n_estimators` – number of trees.
- `max_depth` – tree depth.
- `learning_rate` – step size.
- `compute_sample_weight` - to blanace the imbalanced dataset.
- `eval_metric`

Input data:

- Uses `preprocessing_df_XGB(df)`:
  - Encoded categorical variables.
  - Standard scaled numeric features.
  - Robust scaled skewed features (`Balance_scaled`, `EstimatedSalary_scaled`).
  - Engineered bins (one-hot encoded).


## Training and inference

**Training function:**

 train_xgboost2()

### How to reproduce:
Run the Model_2.py file in the terminal.
** Note: If only one model is chosen to be used, then just run that function and comment out the other function in the function call at the bottom**