import pandas as pd
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

# Load Data
demographic_data = r"Datasets\Client_Data\1_client_demographics.csv"
account_data = r"Datasets\Client_Data\2_account_activity_funding.csv"
trading_data = r"Datasets\Client_Data\3_trading_activity.csv"
behavioural_data = r"Datasets\Client_Data\4_engagement_behavioural.csv"

# Load dataframes
df_demo = pd.read_csv(demographic_data)
df_fund = pd.read_csv(account_data)
df_trade =pd.read_csv(trading_data)
df_behaviour = pd.read_csv(behavioural_data)

# Check out data
print(f"Demographic Data Size:\n", df_demo.shape)

print(f"Account Activity Data Size:\n", df_fund.shape)

print(f"Trading Activity Data Size:\n", df_trade.shape)

print(f"Engagement Behaviour Data Size:\n", df_behaviour.shape)

print(f"Demographic Data:\n", df_demo.head())

print(f"Account Activity Data :\n", df_fund.head())

print(f"Trading Activity Data :\n", df_trade.head())

print(f"Engagement Behaviour Data:\n", df_behaviour.head())

# Clean categorical fields
demo_cat_cols = ["client_id", "province", "employment_status", "risk_profile", "onboarding_completion"]
activity_cat_cols = ["client_id", "account_status"]
trading_cat_cols = ["client_id", "trade_id", "trade_type", "trade_name", "auto_invest_flag", "market_condition", "trade_channel", "stop_loss_or_limit_order"]
behaviour_cat_cols = ["client_id", "investment_style"]

for col in demo_cat_cols:
    df_demo[col]= df_demo[col].astype(str).str.strip()

for col in activity_cat_cols:
    df_fund[col]= df_fund[col].astype(str).str.strip()

for col in trading_cat_cols:
    df_trade[col]= df_trade[col].astype(str).str.strip()

for col in behaviour_cat_cols:
    df_behaviour[col]= df_behaviour[col].astype(str).str.strip()

print(f"Demographic Data:\n", df_demo.head())

print(f"Account Activity Data :\n", df_fund.head())

print(f"Trading Activity Data :\n", df_trade.head())

print(f"Engagement Behaviour Data:\n", df_behaviour.head())
 
# Cannot combine all data until trading data is aggregated
print(f"Unique Clients:", df_trade["client_id"].nunique()) # Checking unique client ID's

print(f"Trading Activity Null Values :\n", df_trade.isnull().sum()) # Checking null values

 # Aggregating the trading data
trade_agg = df_trade.groupby("client_id").agg({
    "trade_id":"count", #activity amount
    "trade_amount" : ["sum", "mean"], #Trade value
    "trade_fee": ["sum", "mean"], # Fees for trade
    "portfolio_allocation_percentage": "mean", # Average
    "holding_period_days": "median", # Holding behaviour
    "auto_invest_flag": "mean", # Automation behaviour
    "quantity": "mean", # Trade size
    "price_per_unit": "mean",
    "stop_loss_or_limit_order" : "mean" 
 })

trade_agg.columns = [
    "number_of_trades", "total_trade_amount", "avg_trade_amount", "total_trade_fee", "avg_trade_fee",
    "avg_portfolio_allocation", "median_holding_period", "auto_invest_ratio", "avg_quantity", "avg_price_per_unit", "stop_loss_ratio"
]
trade_agg = trade_agg.reset_index()
# Feature engineer valuable information for the trade data:
 #
  
# Check null values for the trading activities
print(f"Demographic Null Values\n", df_demo.isnull().sum())

print(f"Account Activity Null Values :\n", df_fund.isnull().sum())



print(f"Engagement Behaviour Null Values:\n", df_behaviour.isnull().sum())



# 24 missing age rows in Demographic Data: replace with median to ensure no outliers affect the data
df_demo["age"] = df_demo["age"].fillna(df_demo["age"].median())

# Account Activity: Null values across the first deposit date, last deposit date, first deposit amount, last deposit amount (all are 2762)
# Could be the "Never Funded" accounts
# df = df_fund[df_fund["account_status" != "Never Funded"]]
# print(df["account_status"].value_counts())
# df.isnull().sum()