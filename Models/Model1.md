### Model 1  (Logistic Regression)

Model 1 is a logistic regression model which specialises in binary classification problems like churn. The code to build Model 1 can be found 
in the 'Model_1.py' file under the 'Models' folder.

## Related code files

- `Models/Model_1.py`
- `Experimental_Setup/Data_Preprocessing.py`
- `Experimental_Results/Model1Performance.py`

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

## Training and inference

**Training function:**

train_logistic_regression()


### How to reproduce:
Run Model_1.py in terminal.
** Note: If only one model is chosen to be used, then just run that function and comment out the other function in the function call at the bottom**