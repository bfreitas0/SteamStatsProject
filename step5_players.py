
import pandas as pd
import csv
import matplotlib.pyplot as plt
import numpy as np
import os

file_path = "Data/steam_games.csv"

with open(file_path, encoding="utf-8-sig", newline="") as file:
    reader = csv.reader(file)
    columns = next(reader)

columns[7:8] = ["Discount", "DLC count"]

df = pd.read_csv(file_path, names=columns, header=0)

df["Pricing Category"] = df["Price"].apply(
    lambda price: "Free" if price == 0 else "Paid"
)

os.makedirs("Graphs", exist_ok=True)

# Descriptive statistics
print("PEAK CCU DESCRIPTIVE STATISTICS")
print("------------------------------")

stats = df.groupby("Pricing Category")["Peak CCU"].agg(
    ["count", "mean", "median", "std", "min", "max"]
)

print(stats.round(2))

# Percentage of games with zero Peak CCU
print("\nGAMES WITH ZERO RECORDED PEAK CCU")
print("--------------------------------")

zero_games = df.groupby("Pricing Category")["Peak CCU"].apply(
    lambda group: (group == 0).sum()
)

total_games = df.groupby("Pricing Category")["Peak CCU"].count()

zero_percentages = (zero_games / total_games) * 100

for category in ["Free", "Paid"]:
    print(
        f"{category}: {zero_games[category]:,} games "
        f"({zero_percentages[category]:.2f}%)"
    )

# Boxplot using log1p transformation
df["Log Peak CCU"] = np.log1p(df["Peak CCU"])

plt.figure(figsize=(8, 5))

data = [
    df[df["Pricing Category"] == "Free"]["Log Peak CCU"],
    df[df["Pricing Category"] == "Paid"]["Log Peak CCU"]
]

plt.boxplot(data, tick_labels=["Free", "Paid"])

plt.title("Peak Concurrent Users by Pricing Category", pad=25)
plt.xlabel("Pricing Category")
plt.ylabel("Log(1 + Peak CCU)")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout(pad=2.5)
plt.savefig("Graphs/peak_ccu_boxplot.png", dpi=300)
plt.show()

# Zero Peak CCU comparison
plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Free", "Paid"],
    [zero_percentages["Free"], zero_percentages["Paid"]]
)

plt.title("Percentage of Games with Zero Recorded Peak CCU", pad=25)
plt.xlabel("Pricing Category")
plt.ylabel("Percentage of Games (%)")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center"
    )

plt.tight_layout(pad=2.5)
plt.savefig("Graphs/zero_peak_ccu.png", dpi=300)
plt.show()
