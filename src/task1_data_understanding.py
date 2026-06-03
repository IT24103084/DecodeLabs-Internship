import os
import pandas as pd

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("data/credit_risk_dataset.csv")

print("\n===== TASK 1: DATA COLLECTION & DATASET UNDERSTANDING =====")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nData types:")
print(df.dtypes)

print("\nDataset information:")
df.info()

print("\nBasic statistics:")
print(df.describe())

description = """
Dataset Description:
This dataset contains information about loan applicants and loan details.
Each row represents one loan applicant.

The dataset includes applicant details such as age, income, home ownership,
employment length, loan intent, loan grade, loan amount, loan interest rate,
loan percentage of income, previous default history, and credit history length.

The target column is loan_status.
loan_status = 0 means the applicant is lower risk.
loan_status = 1 means the applicant is higher risk or has default risk.
"""

print(description)

with open("outputs/task1_dataset_understanding.txt", "w") as file:
    file.write("TASK 1: DATASET UNDERSTANDING\n")
    file.write("=============================\n\n")
    file.write("Dataset Shape:\n")
    file.write(str(df.shape))
    file.write("\n\nColumn Names:\n")
    file.write(str(df.columns.tolist()))
    file.write("\n\nData Types:\n")
    file.write(str(df.dtypes))
    file.write("\n\nBasic Statistics:\n")
    file.write(str(df.describe()))
    file.write("\n\nDataset Description:\n")
    file.write(description)

print("\nTask 1 completed successfully.")