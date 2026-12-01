
import pandas as pd
import csv
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import os

file_path = "Data/steam_games.csv"

with open(file_path, encoding="utf-8-sig", newline="") as file:
    reader = csv.reader(file)
    columns = next(reader)

columns[7:8] = ["Discount", "DLC count"]

df = pd.read_csv(file_path, names=columns, header=0)

price = df["Price"]
peak_ccu = df["Peak CCU"]
log_ccu = np.log1p(peak_ccu)

# Pearson correlation
pearson = stats.pearsonr(price, peak_ccu)

# Spearman correlation
spearman = stats.spearmanr(price, peak_ccu)

# Linear regression using transformed Peak CCU
regression = stats.linregress(price, log_ccu)

print("RESEARCH QUESTION 2: PRICE AND PEAK CCU")
print("---------------------------------------")

print("\nPearson Correlation")
print(f"Correlation: {pearson.statistic:.6f}")
print(f"P-value: {pearson.pvalue:.10f}")

print("\nSpearman Correlation")
print(f"Correlation: {spearman.statistic:.6f}")
print(f"P-value: {spearman.pvalue:.10f}")

print("\nSimple Linear Regression")
print(f"Slope: {regression.slope:.6f}")
print(f"Intercept: {regression.intercept:.6f}")
print(f"R-squared: {regression.rvalue ** 2:.6f}")
print(f"P-value: {regression.pvalue:.10f}")

print("\nRegression Equation:")
print(
    f"log(1 + Peak CCU) = "
    f"{regression.intercept:.4f} + "
    f"{regression.slope:.6f}(Price)"
)

print("\nRegression Decision at alpha = 0.05:")

if regression.pvalue < 0.05:
    print("Reject the null hypothesis.")
else:
    print("Fail to reject the null hypothesis.")

# Scatterplot
os.makedirs("Graphs", exist_ok=True)

plt.figure(figsize=(9, 5))

plt.scatter(price, log_ccu, alpha=0.15, s=10)

x_line = np.linspace(price.min(), price.max(), 200)
y_line = regression.intercept + regression.slope * x_line

plt.plot(x_line, y_line, linewidth=2)

plt.title("Game Price vs. Log-Transformed Peak CCU", pad=25)
plt.xlabel("Game Price (USD)")
plt.ylabel("Log(1 + Peak CCU)")
plt.grid(alpha=0.3)

plt.tight_layout(pad=2.5)
plt.savefig("Graphs/price_vs_peak_ccu.png", dpi=300)
plt.show()
