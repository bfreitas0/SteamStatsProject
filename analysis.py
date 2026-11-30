
import pandas as pd
import csv
from scipy import stats
import numpy as np

file_path = "Data/steam_games.csv"

with open(file_path, encoding="utf-8-sig", newline="") as file:
    reader = csv.reader(file)
    columns = next(reader)

columns[7:8] = ["Discount", "DLC count"]

df = pd.read_csv(file_path, names=columns, header=0)

df["Pricing Category"] = df["Price"].apply(
    lambda price: "Free" if price == 0 else "Paid"
)

free = df[df["Pricing Category"] == "Free"]["Peak CCU"]
paid = df[df["Pricing Category"] == "Paid"]["Peak CCU"]

# Welch's two-sample t-test
test = stats.ttest_ind(free, paid, equal_var=False)

# Calculate the difference in means
difference = free.mean() - paid.mean()

# Calculate standard error and Welch degrees of freedom
se = np.sqrt((free.var() / len(free)) + (paid.var() / len(paid)))

df_welch = (
    (free.var() / len(free) + paid.var() / len(paid)) ** 2
    /
    (
        (free.var() / len(free)) ** 2 / (len(free) - 1)
        +
        (paid.var() / len(paid)) ** 2 / (len(paid) - 1)
    )
)

# Calculate 95% confidence interval
critical_value = stats.t.ppf(0.975, df_welch)

lower = difference - critical_value * se
upper = difference + critical_value * se

print("RESEARCH QUESTION 1: Do free games have a higher average Peak CCU than paid games?")
print("----------------------------------------")

print(f"Free game mean: {free.mean():.4f}")
print(f"Paid game mean: {paid.mean():.4f}")
print(f"Difference in means: {difference:.4f}")

print("\nWelch's Two-Sample T-Test")
print(f"T-statistic: {test.statistic:.4f}")
print(f"Degrees of freedom: {df_welch:.2f}")
print(f"P-value: {test.pvalue:.10f}")

print("\n95% Confidence Interval for the Difference")
print(f"Lower limit: {lower:.4f}")
print(f"Upper limit: {upper:.4f}")

print("\nDecision at alpha = 0.05:")

if test.pvalue < 0.05:
    print("Reject the null hypothesis.")
else:
    print("Fail to reject the null hypothesis.")
