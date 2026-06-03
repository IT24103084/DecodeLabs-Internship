import os
import pandas as pd

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("data/credit_risk_dataset.csv")

print("\n===== TASK 2: DATA CLEANING & PREPROCESSING =====")

print("\nMissing values before cleaning:")
print(df.isnull().sum())

print("\nDuplicate rows before cleaning:")
print(df.duplicated().sum())

df_cleaned = df.copy()

df_cleaned = df_cleaned.drop_duplicates()

df_cleaned["person_emp_length"] = df_cleaned["person_emp_length"].fillna(
    df_cleaned["person_emp_length"].median()
)

df_cleaned["loan_int_rate"] = df_cleaned["loan_int_rate"].fillna(
    df_cleaned["loan_int_rate"].median()
)

print("\nMissing values after cleaning:")
print(df_cleaned.isnull().sum())

print("\nDataset shape before cleaning:", df.shape)
print("Dataset shape after cleaning:", df_cleaned.shape)

df_cleaned.to_csv("outputs/cleaned_credit_risk_dataset.csv", index=False)

with open("outputs/task2_cleaning_summary.txt", "w") as file:
    file.write("TASK 2: DATA CLEANING SUMMARY\n")
    file.write("=============================\n\n")
    file.write("Missing values before cleaning:\n")
    file.write(str(df.isnull().sum()))
    file.write("\n\nDuplicate rows before cleaning:\n")
    file.write(str(df.duplicated().sum()))
    file.write("\n\nMissing values after cleaning:\n")
    file.write(str(df_cleaned.isnull().sum()))
    file.write("\n\nShape before cleaning:\n")
    file.write(str(df.shape))
    file.write("\n\nShape after cleaning:\n")
    file.write(str(df_cleaned.shape))

print("\nTask 2 completed successfully.")
print("Cleaned dataset saved to outputs/cleaned_credit_risk_dataset.csv")