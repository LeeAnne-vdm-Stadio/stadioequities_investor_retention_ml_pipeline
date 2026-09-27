# Import Feature Engineering package 
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)


# Import Libraries #
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Import Engineered Features #

from Feature_Engineering import engineered_features


# Load Data #

dataset = "Datasets\churn.csv"
def load_data(path: str = dataset) :
    df=pd.read_csv(path)

    return df

# Data Exploration #
def explore_data(path=dataset) :
    # Load dataset
    df = pd.read_csv(path)

   
    print(f"Top 5 rows:\n", df.head(5))

    print(f"Information:\n")
    print(df.info())

    print(f"Descriptive Statistics:\n", df.describe())

    print(f"Missing values:\n", df.isnull().sum())

    print(f"Class Balance:\n", df['Exited'].value_counts(normalize=True))

    # Basic visualisations
    plt.figure(figsize=(6,4))
    sns.countplot(x='Exited', data=df)
    plt.title("Churn Distribution")
    plt.show()

    plt.figure(figsize=(6,4))
    sns.histplot(df['CreditScore'], kde=True)
    plt.title("Credit Score Distribution")
    plt.show()

    plt.figure(figsize=(6,4))
    sns.histplot(df['Balance'], kde=True)
    plt.title("Balance Distribution")
    plt.show()

    plt.figure(figsize=(6,4))
    sns.histplot(df['EstimatedSalary'], kde=True)
    plt.title("Estimated Salary Distribution")
    plt.show()

    plt.figure(figsize=(6,4))
    sns.countplot(x='Geography', data=df)
    plt.title("Geography Distribution")
    plt.show()

    plt.figure(figsize=(6,4))
    sns.countplot(x='Gender', data=df)
    plt.title("Gender Distribution")
    plt.show()
 

    return df


# Clean Data #
def cleaning(df):
    df = df.drop(columns= ['RowNumber', 'CustomerId', 'Surname'])
    df= df.dropna()

    return df

def preprocessing_df_LR(df):
       
    #Binary encoding for gender
    df["Gender"] = df["Gender"].map({"Male":1 , "Female":0})
    # One-hot encoding for geography
    df = pd.get_dummies(df, columns =["Geography"], drop_first = True)

    # Add Engineered Features
    df = engineered_features(df)
    # Encode Feature Engineered Features
    engineered_cats = ["CreditScoreBins", "AgeBins", "TenureBins"]

    for col in engineered_cats:
        if col in df.columns:
            df = pd.get_dummies(df, columns=[col], drop_first=True)
    # Scaling 
    scaler= StandardScaler()
    numeric_cols = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]
    df [numeric_cols] = scaler.fit_transform(df[numeric_cols])
   
    
    # Prepare the X and y samples
    y= df["Exited"]
    X= df.drop(columns=["Exited"])

    # Train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
   
    return X_train, X_test, y_train, y_test
   

# Preprocessing the data for XGBoost #
def preprocessing_df_XGB (df):
       
    #Binary encoding for gender
    df["Gender"] = df["Gender"].map({"Male":1 , "Female":0})
    # One-hot encoding for geography
    df = pd.get_dummies(df, columns =["Geography"], drop_first = True)

    # Add Engineered Features
    df = engineered_features(df)
    # Encode Feature Engineered Features
    engineered_cats = ["CreditScoreBins", "AgeBins", "TenureBins"]

    for col in engineered_cats:
        if col in df.columns:
            df = pd.get_dummies(df, columns=[col], drop_first=True)
    # Scaling 
    scaler= StandardScaler()
    numeric_cols = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]
    df [numeric_cols] = scaler.fit_transform(df[numeric_cols])
    # Robust Scaling the data to handle the skewness
    r_scaler=  RobustScaler()
    skew_data = ["Balance", "EstimatedSalary"]

    for var in skew_data:
        df[var + "_scaled"] = r_scaler.fit_transform(df[[var]])
    
    # Prepare the X and y samples
    y= df["Exited"]
    X= df.drop(columns=["Exited"])

    # Train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
   
    return X_train, X_test, y_train, y_test
   
if __name__ == "__main__":
    df = load_data()
    df = cleaning(df)
    explore_data() 
    X_train, X_test, y_train, y_test = preprocessing_df_LR(df)

    X_train, X_test, y_train, y_test = preprocessing_df_XGB(df)
