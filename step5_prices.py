
import pandas as pd
import csv
import matplotlib.pyplot as plt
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

# Overall price statistics
print("GAME PRICE DESCRIPTIVE STATISTICS")
print("---------------------------------")

print(df["Price"].describe().round(2))

# Pricing category counts
print("\nPRICING CATEGORY DISTRIBUTION")
print("-----------------------------")

counts = df["Pricing Category"].value_counts()
percentages = df["Pricing Category"].value_counts(normalize=True) * 100

for category in ["Free", "Paid"]:
    print(
        f"{category}: {counts[category]:,} games "
        f"({percentages[category]:.2f}%)"
    )

# Paid game price statistics
paid_prices = df[df["Price"] > 0]["Price"]

print("\nPAID GAME PRICE STATISTICS")
print("--------------------------")
print(paid_prices.describe().round(2))

# Histogram of paid game prices
plt.figure(figsize=(9, 5))

plt.hist(
    paid_prices,
    bins=40,
    edgecolor="black"
)

plt.title("Distribution of Paid Steam Game Prices", pad=25)
plt.xlabel("Game Price (USD)")
plt.ylabel("Number of Games")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout(pad=2.5)
plt.savefig("Graphs/price_histogram.png", dpi=300)
plt.show()

# Boxplot of paid game prices
plt.figure(figsize=(8, 4))

plt.boxplot(paid_prices, vert=False)

plt.title("Price Distribution of Paid Steam Games", pad=25)
plt.xlabel("Game Price (USD)")
plt.grid(axis="x", alpha=0.3)

plt.tight_layout(pad=2.5)
plt.savefig("Graphs/price_boxplot.png", dpi=300)
plt.show()
