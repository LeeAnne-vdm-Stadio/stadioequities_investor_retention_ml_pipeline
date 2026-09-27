# Import file package #
import sys
import os
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
# Import Libraries and packages #
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import( 
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from Models.Model_1 import train_logistic_regression, train_logistic_regression2, train_logistic_regression3
from Experimental_Setup.Data_Preprocessing import load_data, cleaning, preprocessing_df_LR


# Model Version 1 #################################################################################################################################################################
def evaluate_logistic_regression():
 # Load and preprocess data   
    df= load_data()
    df= cleaning(df)
    X_train, X_test, y_train, y_test = preprocessing_df_LR(df)
# Train model
    model= train_logistic_regression()
# Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

# Metrics
    print(f"Logistic Regression Model Performance : Version 1\n")
    print(f"Accuracy:", accuracy_score(y_test, y_pred))
    print(f"Precision:", precision_score(y_test, y_pred))
    print(f"Recall:", recall_score(y_test, y_pred))
    print(f"F1 Score:", f1_score(y_test, y_pred))
    print(f"ROC-AUC:", roc_auc_score(y_test, y_proba))

    print(f"Confusion_Matrix\n", confusion_matrix(y_test, y_pred))
    print(f"Classification Report:\n", classification_report(y_test, y_pred))



# Model Version 2 #################################################################################################################################################################
# Increased iter by 3000

def evaluate_logistic_regression2():
 # Load and preprocess data   
    df= load_data()
    df= cleaning(df)
    X_train, X_test, y_train, y_test = preprocessing_df_LR(df)
# Train model
    model2= train_logistic_regression2()
# Predictions
    y_pred2 = model2.predict(X_test)
    y_proba2 = model2.predict_proba(X_test)[:, 1]

# Metrics
    print(f"Logistic Regression Model Performance : Version 2\n")
    print(f"Accuracy:", accuracy_score(y_test, y_pred2))
    print(f"Precision:", precision_score(y_test, y_pred2))
    print(f"Recall:", recall_score(y_test, y_pred2))
    print(f"F1 Score:", f1_score(y_test, y_pred2))
    print(f"ROC-AUC:", roc_auc_score(y_test, y_proba2))

    print(f"Confusion_Matrix\n", confusion_matrix(y_test, y_pred2))
    print(f"Classification Report:\n", classification_report(y_test, y_pred2))


# Model Version 2 #################################################################################################################################################################
# Changed solver to liblinear

def evaluate_logistic_regression3():
 # Load and preprocess data   
    df= load_data()
    df= cleaning(df)
    X_train, X_test, y_train, y_test = preprocessing_df_LR(df)
# Train model
    model3= train_logistic_regression3()
# Predictions
    y_pred3 = model3.predict(X_test)
    y_proba3 = model3.predict_proba(X_test)[:, 1]

# Metrics
    print(f"Logistic Regression Model Performance : Version 3\n")
    print(f"Accuracy:", accuracy_score(y_test, y_pred3))
    print(f"Precision:", precision_score(y_test, y_pred3))
    print(f"Recall:", recall_score(y_test, y_pred3))
    print(f"F1 Score:", f1_score(y_test, y_pred3))
    print(f"ROC-AUC:", roc_auc_score(y_test, y_proba3))

    print(f"Confusion_Matrix\n", confusion_matrix(y_test, y_pred3))
    print(f"Classification Report:\n", classification_report(y_test, y_pred3))



if __name__ == "__main__":
    evaluate_logistic_regression()
    evaluate_logistic_regression2()
    evaluate_logistic_regression3()