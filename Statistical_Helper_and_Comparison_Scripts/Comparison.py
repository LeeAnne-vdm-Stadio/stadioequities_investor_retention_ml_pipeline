import sys
import os
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# Import other packages
from Experimental_Setup.Data_Preprocessing import (
    load_data,
    cleaning,
    preprocessing_df_LR,
    preprocessing_df_XGB
)

from Models.Model_1 import train_logistic_regression   # Best LR version
from Models.Model_2 import train_xgboost2              # Best XGB version

def evaluate_model(model,X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return{"Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba)}

def compare_models():
    # Clean and preprocess data for LR
    df= load_data()
    df = cleaning(df)
    X_train_LR, X_test_LR, y_train_LR, y_test_LR = preprocessing_df_LR(df)

    # Clean and preprocess data for XGBoost
    df2 = load_data()
    df2 = cleaning(df2)
    X_train_XGB, X_test_XGB, y_train_XGB, y_test_XGB = preprocessing_df_XGB(df2)

    # Train best models
    lr_best = train_logistic_regression()
    xgb_best = train_xgboost2()

    #Evaluate both
    results = { "Best Logistic Regression Model":evaluate_model(lr_best, X_test_LR, y_test_LR),
                "Best XGBoost Model": evaluate_model(xgb_best, X_test_XGB, y_test_XGB)}
# Convert to dataframe for easier comparison
    results_df= pd.DataFrame(results).T
    print(f"Model Comparison\n", results_df)

    return results_df

if __name__ == "__main__":
    compare_models() 
