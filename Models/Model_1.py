# Import file package #
import sys
import os
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# Import Libraries #
import pandas as pd
from sklearn.linear_model import LogisticRegression
from Experimental_Setup.Data_Preprocessing import load_data, cleaning, preprocessing_df_LR


# Model Version 1 #################################################################################################################################################################
# Set up logitsic regression function #
def train_logistic_regression():
    df = load_data()
    df = cleaning (df)
    X_train, X_test, y_train, y_test = preprocessing_df_LR(df)

# Insert class balancing via class weight to balance out the disproportionate dataset
    model = LogisticRegression(max_iter = 2000, class_weight = "balanced", solver= "lbfgs")

    model.fit(X_train, y_train)

    # predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return model


# Model Version 2 #################################################################################################################################################################
# Convergence iteration increased to 5000 
 
def train_logistic_regression2():
    df = load_data()
    df = cleaning (df)
    X_train, X_test, y_train, y_test = preprocessing_df_LR(df)

# Insert class balancing via class weight to balance out the disproportionate dataset
    model2 = LogisticRegression(max_iter = 5000, class_weight = "balanced", solver= "lbfgs")

    model2.fit(X_train, y_train)

    # predictions
    y_pred2 = model2.predict(X_test)
    y_proba2 = model2.predict_proba(X_test)[:, 1]

    return model2


# Model Version 3 #################################################################################################################################################################
# Using liblinear solver for multicolinearity

def train_logistic_regression3():
    df = load_data()
    df = cleaning (df)
    X_train, X_test, y_train, y_test = preprocessing_df_LR(df)

# Insert class balancing via class weight to balance out the disproportionate dataset
    model3 = LogisticRegression(max_iter = 2000, class_weight = "balanced", solver= "liblinear")

    model3.fit(X_train, y_train)

    # predictions
    y_pred3 = model3.predict(X_test)
    y_proba3 = model3.predict_proba(X_test)[:, 1]

    return model3

if __name__ == "__main__":
    train_logistic_regression()
    train_logistic_regression2()
    train_logistic_regression3()
