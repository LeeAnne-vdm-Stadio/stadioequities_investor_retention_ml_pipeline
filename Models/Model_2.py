# Import file package #
import sys
import os
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# Import Libraries #
import sys
import os
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

# import preprocessing package #
from Experimental_Setup.Data_Preprocessing import load_data, cleaning, preprocessing_df_XGB

# Model Version 1 #################################################################################################################################################################
# Build Model #
def train_xgboost():
    #Load and preprocess data
    df = load_data()
    df = cleaning(df)
    X_train, X_test, y_train, y_test = preprocessing_df_XGB(df)

    # Implement a balancing technique to balance out the skewed dataset
    weights = compute_sample_weight(class_weight = "balanced", y= y_train)

    # XG-Boost model
    model = XGBClassifier(n_estimators= 300, learning_rate = 0.05, max_depth = 4, subsample = 0.8, colsample_bytree = 0.8, random_state= 42, eval_metric= "logloss")

    model.fit(X_train, y_train, sample_weight = weights)

    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1]

    return model

 # Model Version 2 #################################################################################################################################################################
# Decreased the learning rate, increased the number of trees and increased the depth slightly to see if scores would improve.
# Build Model #
def train_xgboost2():
    #Load and preprocess data
    df = load_data()
    df = cleaning(df)
    X_train, X_test, y_train, y_test = preprocessing_df_XGB(df)

    # Implement a balancing technique to balance out the skewed dataset
    weights = compute_sample_weight(class_weight = "balanced", y= y_train)

    # XG-Boost model
    model2 = XGBClassifier(n_estimators= 500, learning_rate = 0.03, max_depth = 5, subsample = 0.8, colsample_bytree = 0.8, random_state= 42, eval_metric= "logloss")

    model2.fit(X_train, y_train, sample_weight = weights)

    # Predictions
    y_pred2 = model2.predict(X_test)
    y_proba2 = model2.predict_proba(X_test)[:,1]

    return model2

if __name__ == "__main__":
    train_xgboost()
    train_xgboost2()
