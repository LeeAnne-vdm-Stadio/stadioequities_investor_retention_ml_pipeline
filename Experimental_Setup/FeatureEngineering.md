### Feature Engineering

In this project, extra features were engineered to enhance model performance. The code is in the Feature_Engineering.py file under the Experimental_Setup folder.
 Some features include the:
- BalanceSalary Ratio
- HighBalanceFlag 
- Binned categories (via pd.cut())
- BalanceCreditInteraction
- AgeTenureInteraction

## Related code files

- `Experimental_Setup/Data_Preprocessing.py`

## Engineered features

**Function:** `engineered_features(df)` 

Typical engineered features include:

- **Binned features:**
  - `CreditScoreBins` – groups credit scores into discrete risk bands.
  - `AgeBins` – groups ages into categories (e.g. young, middle, senior).
  - `TenureBins` – groups tenure into categories (e.g. short, medium, long).

These bins are later one-hot encoded in:

- `preprocessing_df_LR`
- `preprocessing_df_XGB`


## Rationale

- Binning continuous variables helps capture non-linear relationships.
- XGBoost can exploit both raw numeric features and binned categories.

## How to use

Feature engineering is applied automatically when you call:
preprocessing_df_LR(df)
preprocessing_df_XGB(df)

OR 

Run the Feature_Engineering.py file.
** Note: If only one model is chosen, then just run that function and comment out the other function in the function call at the bottom**