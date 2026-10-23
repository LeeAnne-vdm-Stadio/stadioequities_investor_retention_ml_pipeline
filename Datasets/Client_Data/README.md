# STADIOEquities — Investor Retention: Data Extract

Four datasets joined on `client_id`, covering accounts created between January 2022 and June 2026. **Extract date: 2026/09/06 20:39.** Datetimes use `yyyy/MM/dd HH:mm` as specified. All monetary values are **ZAR decimals**. Age is constrained to 16-100; provinces use the exact nine labels given.

## Files

### `1_client_demographics.csv`
One row per client — demographics and onboarding.  
Rows: 5,233

| Column | Description |
|---|---|
| `client_id` | String |
| `account_creation_date` | Datetime |
| `age` | Integer |
| `gender` | Categorical |
| `province` | Categorical |
| `employment_status` | Categorical |
| `income_bracket` | Categorical |
| `risk_profile` | Categorical |
| `onboarding_completion` | Boolean |

### `2_account_activity_funding.csv`
One row per client — deposits, withdrawals, portfolio and status.  
Rows: 5,218

| Column | Description |
|---|---|
| `client_id` | String |
| `first_deposit_date` | Datetime |
| `last_deposit_date` | Datetime |
| `first_deposit_amount` | Numeric |
| `last_deposit_amount` | Numeric |
| `total_deposit_value` | Numeric |
| `number_of_deposits` | Integer |
| `total_withdrawal_amount` | Numeric |
| `number_of_withdrawals` | Integer |
| `account_status` | Categorical |
| `portfolio_value` | Numeric |

### `3_trading_activity.csv`
One row per executed trade.  
Rows: 18,945

| Column | Description |
|---|---|
| `client_id` | String |
| `trade_id` | String |
| `trade_date` | Datetime |
| `trade_type` | Categorical |
| `trade_name` | String |
| `trade_action` | Categorical |
| `trade_amount` | Numeric |
| `quantity` | Numeric |
| `price_per_unit` | Numeric |
| `trade_fee` | Numeric |
| `portfolio_allocation_percentage` | Numeric |
| `holding_period_days` | Integer |
| `auto_invest_flag` | Boolean |
| `market_condition` | Categorical |
| `trade_channel` | Categorical |
| `stop_loss_or_limit_order` | Boolean |

### `4_engagement_behavioural.csv`
One row per client — engagement and behavioural measures.  
Rows: 5,218

| Column | Description |
|---|---|
| `client_id` | String |
| `app_login_frequency` | Integer |
| `last_login_date` | Datetime |
| `watchlist_count` | Integer |
| `completed_education_modules` | Integer |
| `notification_click_through_rate` | Numeric |
| `investment_style` | Categorical |
| `support_tickets_logged` | Integer |
| `marketing_emails_opened` | Integer |

## Data quality notes

This is an extract from live operational systems and has **not** been cleaned. Expect:

- Missing values in optional / conditionally-populated fields
- Inconsistent casing and stray whitespace in some free-text and categorical fields
- A small number of duplicate records
- Occasional out-of-range or implausible values from data-capture errors
- Some date fields captured in inconsistent formats

**Target:** `account_status` in `2_account_activity_funding.csv`, using the five values you specified: Active, No Activity for 30 Days, No Activity for 60 Days, Dormant (Inactive for 6+ Month's), Never Funded.

For a binary dormancy model, `Dormant (Inactive for 6+ Month's)` is the positive class. Note the status is **ordinal** — the four funded statuses form a natural progression from Active through to dormant, so an ordinal model is a reasonable alternative to binary. `Never Funded` is not part of that progression; it is a separate population and should be excluded from a dormancy model (they cannot go dormant, having never been active) but is the right target for a separate activation model.

**How `account_status` is derived:** days between the client's most recent activity — a deposit, a trade or a login — and the extract date. Under 30 days = Active; 30-59 = No Activity for 30 Days; 60-179 = No Activity for 60 Days; 180+ = Dormant.

**Leakage warning — the important one here.** `last_login_date` in table 4 and `last_deposit_date` in table 2 are two of the three inputs to `account_status`. Using either as a feature, or any days-since-last-activity derivative of them, reproduces the label. The same applies to the most recent `trade_date` in table 3. Build features from the **earlier** part of each client's history and predict the status at extract date.

**`investment_style` is derived from behaviour**, as specified — it is the client's dominant trade type, with `Diversified` where three or more types are held, `Passive/Auto-invest` for clients whose trades are mostly recurring, `Speculative` for aggressive crypto-heavy clients, and `Inactive` for clients with no trades at all. Because it is derived from the trading data, it is mildly redundant with table 3 rather than independent evidence.

**Field notes**
- `holding_period_days` is **blank for Buy trades**, as specified, and populated only on Sells.
- `portfolio_allocation_percentage` is the share of the client's portfolio in that instrument immediately after the trade, 0-1.
- `market_condition` is derived from market data at the time of the trade — it is the optional field in your request and is supplied.
- Never-funded clients have blank deposit dates, zero totals and no rows at all in `3_trading_activity.csv`.
- `notification_click_through_rate` is a proportion 0-1, not a percentage.

_Synthetic data supplied for the CAP182 capstone project. Not real client data._