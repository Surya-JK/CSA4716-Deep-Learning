import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load a CSV dataset if available; otherwise create a sample dataset.
try:
    data = pd.read_csv("data.csv")
    numeric = data.select_dtypes(include="number")
    if numeric.empty:
        raise ValueError("No numerical columns found.")
except (FileNotFoundError, ValueError):
    data = pd.DataFrame({
        "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8],
        "Test_Score": [42, 48, 55, 61, 67, 73, 81, 88],
        "Attendance": [60, 65, 70, 72, 78, 85, 90, 95]
    })
    numeric = data

print("Mean:\n", numeric.mean())
print("\nMedian:\n", numeric.median())
print("\nVariance:\n", numeric.var())
print("\nStandard deviation:\n", numeric.std())
print("\nCovariance:\n", numeric.cov())

numeric.hist(figsize=(9, 6), bins=8)
plt.suptitle("Distribution of Numerical Attributes")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
plt.imshow(numeric.cov(), cmap="coolwarm", interpolation="nearest")
plt.colorbar(label="Covariance")
plt.xticks(range(len(numeric.columns)), numeric.columns, rotation=30)
plt.yticks(range(len(numeric.columns)), numeric.columns)
plt.title("Covariance Matrix")
plt.tight_layout()
plt.show()
