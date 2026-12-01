
import pandas as pd
import csv
from scipy.stats import chi2_contingency
import numpy as np

file_path = "Data/steam_games.csv"

with open(file_path, encoding="utf-8-sig", newline="") as file:
    reader = csv.reader(file)
    columns = next(reader)

columns[7:8] = ["Discount", "DLC count"]

df = pd.read_csv(file_path, names=columns, header=0)

df["Pricing Category"] = np.where(
    df["Price"] == 0, "Free", "Paid"
)

df["Player Activity"] = np.where(
    df["Peak CCU"] > 0,
    "Recorded Activity",
    "No Recorded Activity"
)

# Create contingency table
table = pd.crosstab(
    df["Pricing Category"],
    df["Player Activity"]
)

# Perform chi-square test
chi2, p_value, degrees_freedom, expected = chi2_contingency(table)

# Calculate Cramer's V
total = table.to_numpy().sum()
cramers_v = np.sqrt(
    chi2 / (total * min(table.shape[0] - 1, table.shape[1] - 1))
)

print("RESEARCH QUESTION 3: PRICING CATEGORY AND PLAYER ACTIVITY")
print("--------------------------------------------------------")

print("\nContingency Table:")
print(table)

print("\nPercentages Within Each Pricing Category:")
print(table.div(table.sum(axis=1), axis=0) * 100)

print("\nExpected Frequencies:")
print(pd.DataFrame(
    expected,
    index=table.index,
    columns=table.columns
))

print("\nChi-Square Test Results")
print(f"Chi-square statistic: {chi2:.4f}")
print(f"Degrees of freedom: {degrees_freedom}")
print(f"P-value: {p_value:.10f}")
print(f"Cramer's V: {cramers_v:.4f}")

print("\nDecision at alpha = 0.05:")

if p_value < 0.05:
    print("Reject the null hypothesis.")
else:
    print("Fail to reject the null hypothesis.")
