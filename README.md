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
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_eda_visualization.ipynb
│   └── 05_model_building.ipynb
│
├── outputs/
│   ├── cleaned_credit_risk_dataset.csv
│   ├── feature_engineered_credit_risk_dataset.csv
│   ├── feature_importance.csv
│   └── graphs/
│
├── README.md
├── requirements.txt
└── .gitignore