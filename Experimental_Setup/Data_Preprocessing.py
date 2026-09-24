# Import Libraries #
import pandas as pd
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load Data #

dataset = "Datasets\churn.csv"
def load_data(path: str = dataset) :
    df=pd.read_csv()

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

    # Correlation heatmap
    plt.figure(figsize=(12,8))
    sns.heatmap(df.corr(), annot=False, cmap='coolwarm')
    plt.title("Correlation Heatmap")
    plt.show()

    return df


if __name__ == "__main__":
    explore_data()

# Clean Data #
def cleaning(df):
    drop_columns = df.drop(columns= ['RowNumber', 'CustomerId', 'Surname'])
    df= df.dropna()

    return df

# Encoding The Data #
def preprocessing_df (df):
    df["Gender"] = df["Gender"].map({"Male":1 , "Female":0})
    df = pd.get_dummies(df, columns =["Geography"], drop_first = True)


