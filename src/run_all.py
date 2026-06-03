import subprocess
import sys

tasks = [
    "src/task1_data_understanding.py",
    "src/task2_data_cleaning.py",
    "src/task3_feature_engineering.py",
    "src/task4_eda_visualization.py",
    "src/task5_model_building.py"
]

for task in tasks:
    print("\n========================================")
    print(f"Running {task}")
    print("========================================\n")

    result = subprocess.run([sys.executable, task])

    if result.returncode != 0:
        print(f"\nError occurred while running {task}")
        break

print("\nAll tasks completed.")