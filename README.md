# Credit Risk Prediction - Decode Labs Data Science Internship Project

## Project Overview

This project was completed as part of the Decode Labs Data Science Internship project.

The goal of this project is to analyze a credit risk dataset and build a machine learning model to predict whether a loan applicant is low risk or high risk.

The dataset contains loan applicant information such as age, income, home ownership, employment length, loan intent, loan grade, loan amount, interest rate, loan percentage of income, previous default history, and credit history length.

The target column is `loan_status`.

- `loan_status = 0` → Low risk applicant
- `loan_status = 1` → High risk / default risk applicant

---

## Tasks Completed

This project follows the main Data Science task areas given in the Decode Labs internship task PDF:

1. Data Collection & Dataset Understanding
2. Data Cleaning & Preprocessing
3. Feature Engineering
4. Exploratory Data Analysis and Data Visualization
5. Predictive Model Building

---

## Project Structure

```text
Credit-Risk-Prediction-DecodeLabs/
│
├── data/
│   └── credit_risk_dataset.csv
│
├── outputs/
│   ├── cleaned_credit_risk_dataset.csv
│   ├── feature_engineered_credit_risk_dataset.csv
│   ├── feature_importance.csv
│   ├── task1_dataset_understanding.txt
│   ├── task2_cleaning_summary.txt
│   ├── task3_feature_engineering_summary.txt
│   ├── task4_eda_summary.txt
│   ├── task5_model_summary.txt
│   │
│   └── graphs/
│       ├── loan_status_distribution.png
│       ├── income_distribution.png
│       ├── loan_amount_distribution.png
│       ├── loan_status_by_home_ownership.png
│       ├── loan_status_by_loan_intent.png
│       ├── loan_status_by_loan_grade.png
│       ├── risk_score_vs_loan_status.png
│       ├── correlation_heatmap.png
│       ├── logistic_regression_confusion_matrix.png
│       ├── random_forest_confusion_matrix.png
│       └── top_10_feature_importance.png
│
├── src/
│   ├── task1_data_understanding.py
│   ├── task2_data_cleaning.py
│   ├── task3_feature_engineering.py
│   ├── task4_eda_visualization.py
│   ├── task5_model_building.py
│   └── run_all.py
│
├── README.md
├── requirements.txt
└── .gitignore