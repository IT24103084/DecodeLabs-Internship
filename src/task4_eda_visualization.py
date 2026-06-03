import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("outputs", exist_ok=True)
os.makedirs("outputs/graphs", exist_ok=True)

df_fe = pd.read_csv("outputs/feature_engineered_credit_risk_dataset.csv")

print("\n===== TASK 4: EDA & DATA VISUALIZATION =====")

print("\nTarget value counts:")
print(df_fe["loan_status"].value_counts())

print("\nTarget percentage:")
print(df_fe["loan_status"].value_counts(normalize=True) * 100)

print("\nAverage numerical values grouped by loan_status:")
print(df_fe.groupby("loan_status").mean(numeric_only=True))

numeric_corr = df_fe.select_dtypes(include=["int64", "float64"]).corr()

print("\nCorrelation with loan_status:")
print(numeric_corr["loan_status"].sort_values(ascending=False))

with open("outputs/task4_eda_summary.txt", "w") as file:
    file.write("TASK 4: EDA SUMMARY\n")
    file.write("===================\n\n")
    file.write("Target Value Counts:\n")
    file.write(str(df_fe["loan_status"].value_counts()))
    file.write("\n\nTarget Percentage:\n")
    file.write(str(df_fe["loan_status"].value_counts(normalize=True) * 100))
    file.write("\n\nCorrelation with Loan Status:\n")
    file.write(str(numeric_corr["loan_status"].sort_values(ascending=False)))
    file.write(
        "\n\nEDA Findings:\n"
        "1. loan_status shows whether an applicant is low risk or high risk.\n"
        "2. loan_percent_income and loan_int_rate are important risk-related features.\n"
        "3. Previous default history can affect loan risk.\n"
        "4. Risk score summarizes several risk indicators.\n"
    )

print("\nSaving graphs...")

plt.figure(figsize=(6, 4))
sns.countplot(x="loan_status", data=df_fe)
plt.title("Loan Status Distribution")
plt.xlabel("Loan Status: 0 = Low Risk, 1 = High Risk")
plt.ylabel("Count")
plt.savefig("outputs/graphs/loan_status_distribution.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.histplot(df_fe["person_income"], bins=30, kde=True)
plt.title("Income Distribution")
plt.xlabel("Person Income")
plt.ylabel("Frequency")
plt.savefig("outputs/graphs/income_distribution.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.histplot(df_fe["loan_amnt"], bins=30, kde=True)
plt.title("Loan Amount Distribution")
plt.xlabel("Loan Amount")
plt.ylabel("Frequency")
plt.savefig("outputs/graphs/loan_amount_distribution.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.countplot(x="person_home_ownership", hue="loan_status", data=df_fe)
plt.title("Loan Status by Home Ownership")
plt.xlabel("Home Ownership")
plt.ylabel("Count")
plt.xticks(rotation=30)
plt.savefig("outputs/graphs/loan_status_by_home_ownership.png")
plt.close()

plt.figure(figsize=(10, 5))
sns.countplot(x="loan_intent", hue="loan_status", data=df_fe)
plt.title("Loan Status by Loan Intent")
plt.xlabel("Loan Intent")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.savefig("outputs/graphs/loan_status_by_loan_intent.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.countplot(x="loan_grade", hue="loan_status", data=df_fe)
plt.title("Loan Status by Loan Grade")
plt.xlabel("Loan Grade")
plt.ylabel("Count")
plt.savefig("outputs/graphs/loan_status_by_loan_grade.png")
plt.close()

plt.figure(figsize=(7, 5))
sns.countplot(x="risk_score", hue="loan_status", data=df_fe)
plt.title("Risk Score vs Loan Status")
plt.xlabel("Risk Score")
plt.ylabel("Count")
plt.savefig("outputs/graphs/risk_score_vs_loan_status.png")
plt.close()

plt.figure(figsize=(10, 7))
sns.heatmap(numeric_corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("outputs/graphs/correlation_heatmap.png")
plt.close()

print("\nTask 4 completed successfully.")
print("Graphs saved inside outputs/graphs folder.")