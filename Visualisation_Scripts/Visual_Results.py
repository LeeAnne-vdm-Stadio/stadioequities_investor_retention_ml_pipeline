# Import Libraries
import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# Import Packages
from Experimental_Setup.Data_Preprocessing import (
    load_data,
    cleaning,
    preprocessing_df_LR,
    preprocessing_df_XGB
)

from Models.Model_1 import train_logistic_regression #model 1
from Models.Model_2 import train_xgboost2 # model 2

# Data preprocessing
df = load_data()
df = cleaning(df)
X_train_LR, X_test_LR, y_train_LR, y_test_LR = preprocessing_df_LR(df)

df2 = load_data()
df2 = cleaning(df2)
X_train_XGB, X_test_XGB, y_train_XGB, y_test_XGB = preprocessing_df_XGB(df2)

# Train models
model1 = train_logistic_regression()   
model2 = train_xgboost2() 

model1_pred = model1.predict(X_test_LR)
model1_proba = model1.predict_proba(X_test_LR)[:, 1]

model2_pred = model2.predict(X_test_XGB)
model2_proba = model2.predict_proba(X_test_XGB)[:, 1]


# Plot confusion matrix
def plot_confusion_matrix_m1():
    cm= confusion_matrix(y_test_LR, model1_pred)

    plt.figure(figsize = (6,5))
    sns.heatmap(cm, annot = True, fmt = 'd', cmap='Blues',
    xticklabels= ['No Exit (0)', 'Exit (1)'],
    yticklabels= ['No Exit (0)', 'Exit (1)'])

    plt.title("Logistic Regression Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("Model_1_Comparison_Confusion_Matrix.png")

def plot_confusion_matrix_m2():
    cm= confusion_matrix(y_test_XGB, model2_pred)

    plt.figure(figsize = (6,5))
    sns.heatmap(cm, annot = True, fmt = 'd', cmap='Greens',
    xticklabels= ['No Exit (0)', 'Exit (1)'],
    yticklabels= ['No Exit (0)', 'Exit (1)'])

    plt.title("XGBoost Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("Model_2_Comparison_Confusion_Matrix.png")

# Plot ROC Curve
def plot_roc_curve_model1():
    fpr, tpr, _ = roc_curve(y_test_LR, model1_proba)
    auc= roc_auc_score(y_test_LR, model1_proba)

    plt.figure(figsize = (7,6))
    plt.plot(fpr, tpr, label=f"Model 1 (LR) – AUC = {auc:.3f}")
    plt.plot([0,1],[0,1], 'k--')
    plt.title(f"AUC-ROC Curve - Logistic Regression (Model 1)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("Model_1_Comparison_ROC_Curve.png")
    

def plot_roc_curve_model2():
    fpr, tpr, _ = roc_curve(y_test_XGB, model2_proba)
    auc= roc_auc_score(y_test_XGB, model2_proba)

    plt.figure(figsize = (7,6))
    plt.plot(fpr, tpr, label=f"Model 2 (XGB) – AUC = {auc:.3f}", color='green')
    plt.plot([0,1],[0,1], 'k--')
    plt.title(f"AUC-ROC Curve - XGBoost (Model 2)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("Model_2_Comparison_ROC_Curve.png")
    

# Call functions
plot_confusion_matrix_m1()
plot_confusion_matrix_m2()
plot_roc_curve_model1()
plot_roc_curve_model2()