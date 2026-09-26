# Import Libraries #
import pandas as pd
import numpy as np

# Make function for feature engineered columns

def engineered_features(df):
    #Balance to salary ratio
    if "Balance" in df.columns and "EstimatedSalary" in df.columns:
        df["BalanceSalaryRatio"] = df["Balance"] / (df["EstimatedSalary"]+1)
    # High balance tag
    if "Balance" in df.columns:
        median_balance = df["Balance"].median()
        df["HighBalanceFlag"] = (df["Balance"]>median_balance).astype(int)
    #Credit score bins
    if "CreditScore" in df.columns:
        pd.cut(df["CreditScore"], bins=[0, 500, 600, 700, 800],
                labels = ["very low", "low", "medium", "high"] )
    # Age bins
    if "Age" in df.columns:
        df["AgeBucket"]=pd.cut(df["Age"], bins= [0,25, 45, 65, 100],
                    labels = ["youth", "adults", "retired", "senior"])
    # Tenure bins
    if "Tenure" in df.columns:
        df["TenureBuckets"]= pd.cut(
                df["Tenure"],
                bins=[0,2,5,10,15,20],
                labels = ["new", "loyal freshers", "mid", "commited", "long-time loyalists"]
        )
    # Relationship correlation features
    if "Balance_scaled" in df.columns and "CreditScore" in df.columns:
        df["BalanceCreditInteraction"] = df["Balance_scaled"] * df["CreditScore"]

    if "Age" in df.columns and "Tenure" in df.columns:
        df["AgeTenureInteraction"] = df["Age"] * df["Tenure"]

    return df