import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

os.makedirs("outputs", exist_ok=True)
os.makedirs("outputs/graphs", exist_ok=True)

df_fe = pd.read_csv("outputs/feature_engineered_credit_risk_dataset.csv")

print("\n===== TASK 5: PREDICTIVE MODEL BUILDING =====")

df_model = pd.get_dummies(df_fe, drop_first=True)

X = df_model.drop("loan_status", axis=1)
y = df_model["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_scaled, y_train)

y_pred_log = log_model.predict(X_test_scaled)

log_accuracy = accuracy_score(y_test, y_pred_log)

print("\nLogistic Regression Accuracy:")
print(log_accuracy)

print("\nLogistic Regression Classification Report:")
print(classification_report(y_test, y_pred_log))

cm_log = confusion_matrix(y_test, y_pred_log)

plt.figure(figsize=(6, 4))
sns.heatmap(cm_log, annot=True, fmt="d", cmap="Blues")
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("outputs/graphs/logistic_regression_confusion_matrix.png")
plt.close()

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, y_pred_rf)

print("\nRandom Forest Accuracy:")
print(rf_accuracy)

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, y_pred_rf))

cm_rf = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(6, 4))
sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Greens")
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("outputs/graphs/random_forest_confusion_matrix.png")
plt.close()

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))

feature_importance.to_csv("outputs/feature_importance.csv", index=False)

plt.figure(figsize=(10, 6))
sns.barplot(
    x="Importance",
    y="Feature",
    data=feature_importance.head(10)
)
plt.title("Top 10 Important Features - Random Forest")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.savefig("outputs/graphs/top_10_feature_importance.png")
plt.close()

print("\n===== FINAL MODEL COMPARISON =====")
print("Logistic Regression Accuracy:", log_accuracy)
print("Random Forest Accuracy:", rf_accuracy)

if rf_accuracy > log_accuracy:
    best_model = "Random Forest"
elif log_accuracy > rf_accuracy:
    best_model = "Logistic Regression"
else:
    best_model = "Both models performed equally"

print("Best Model:", best_model)

with open("outputs/task5_model_summary.txt", "w") as file:
    file.write("TASK 5: PREDICTIVE MODEL SUMMARY\n")
    file.write("================================\n\n")
    file.write(f"Logistic Regression Accuracy: {log_accuracy}\n")
    file.write(f"Random Forest Accuracy: {rf_accuracy}\n")
    file.write(f"Best Model: {best_model}\n\n")
    file.write("Logistic Regression Classification Report:\n")
    file.write(classification_report(y_test, y_pred_log))
    file.write("\nRandom Forest Classification Report:\n")
    file.write(classification_report(y_test, y_pred_rf))
    file.write("\n\nTop 10 Important Features:\n")
    file.write(str(feature_importance.head(10)))

print("\nTask 5 completed successfully.")
print("Model results saved inside outputs folder.")