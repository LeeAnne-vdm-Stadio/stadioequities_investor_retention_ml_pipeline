# Import file package #
import sys
import os
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# Import Libraries #
import pandas as pd
from sklearn.linear_model import LogisticRegression
from Experimental_Setup.Data_Preprocessing import load_data, cleaning, preprocessing_df


# Set up logitsic regression function #
def train_logistic_regression():
    df = load_data()
    df = cleaning (df)
    X_train, X_test, y_train, y_test = preprocessing_df(df)

# Insert class balancing via class weight to balance out the disproportionate dataset
    model = LogisticRegression(max_iter = 1000, class_weight = "balanced", solver= "lbfgs")

    model.fit(X_train, y_train)

    # predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return model
if __name__ == "__main__":
    train_logistic_regression()

