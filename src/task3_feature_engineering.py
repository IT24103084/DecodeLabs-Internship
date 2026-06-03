import os
import pandas as pd

os.makedirs("outputs", exist_ok=True)

df_cleaned = pd.read_csv("outputs/cleaned_credit_risk_dataset.csv")

print("\n===== TASK 3: FEATURE ENGINEERING =====")

df_fe = df_cleaned.copy()


def age_group(age):
    if age < 25:
        return "Young"
    elif age < 40:
        return "Adult"
    elif age < 60:
        return "Middle_Aged"
    else:
        return "Senior"


def income_level(income):
    if income < 30000:
        return "Low_Income"
    elif income < 70000:
        return "Medium_Income"
    else:
        return "High_Income"


def loan_amount_category(amount):
    if amount < 5000:
        return "Small_Loan"
    elif amount < 15000:
        return "Medium_Loan"
    else:
        return "Large_Loan"


def interest_rate_category(rate):
    if rate < 8:
        return "Low_Interest"
    elif rate < 15:
        return "Medium_Interest"
    else:
        return "High_Interest"


def credit_history_category(length):
    if length < 3:
        return "Short_History"
    elif length < 7:
        return "Medium_History"
    else:
        return "Long_History"


df_fe["age_group"] = df_fe["person_age"].apply(age_group)
df_fe["income_level"] = df_fe["person_income"].apply(income_level)
df_fe["loan_amount_category"] = df_fe["loan_amnt"].apply(loan_amount_category)
df_fe["interest_rate_category"] = df_fe["loan_int_rate"].apply(interest_rate_category)
df_fe["credit_history_category"] = df_fe["cb_person_cred_hist_length"].apply(
    credit_history_category
)

df_fe["risk_score"] = (
    (df_fe["person_income"] < 30000).astype(int)
    + (df_fe["loan_percent_income"] > 0.30).astype(int)
    + (df_fe["loan_int_rate"] > 15).astype(int)
    + (df_fe["cb_person_default_on_file"] == "Y").astype(int)
    + (df_fe["person_emp_length"] < 2).astype(int)
)

print("\nFirst 5 rows after feature engineering:")
print(df_fe.head())

print("\nNew columns:")
print(df_fe.columns)

df_fe.to_csv("outputs/feature_engineered_credit_risk_dataset.csv", index=False)

with open("outputs/task3_feature_engineering_summary.txt", "w") as file:
    file.write("TASK 3: FEATURE ENGINEERING SUMMARY\n")
    file.write("===================================\n\n")
    file.write("Created new features:\n")
    file.write("- age_group\n")
    file.write("- income_level\n")
    file.write("- loan_amount_category\n")
    file.write("- interest_rate_category\n")
    file.write("- credit_history_category\n")
    file.write("- risk_score\n\n")
    file.write(
        "The risk_score was created using income, loan percent income, "
        "interest rate, previous default history, and employment length."
    )

print("\nTask 3 completed successfully.")
print("Feature engineered dataset saved.")