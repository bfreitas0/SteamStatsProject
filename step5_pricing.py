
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

counts = df["Pricing Category"].value_counts()
percentages = df["Pricing Category"].value_counts(normalize=True) * 100

print("PRICING CATEGORY DISTRIBUTION")
print("-----------------------------")

for category in ["Free", "Paid"]:
    print(
        f"{category}: {counts[category]:,} games "
        f"({percentages[category]:.2f}%)"
    )

os.makedirs("Graphs", exist_ok=True)

plt.figure(figsize=(8, 5))

bars = plt.bar(
    counts.index,
    counts.values
)

plt.title(
    "Distribution of Free and Paid Steam Games",
    pad=25
)
plt.xlabel("Pricing Category")
plt.ylabel("Number of Games")

plt.grid(axis="y", alpha=0.3)

for bar, category in zip(bars, counts.index):
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{int(height):,}\n({percentages[category]:.2f}%)",
        ha="center",
        va="bottom"
    )

plt.tight_layout(pad=2.5)
plt.savefig("Graphs/pricing_distribution.png", dpi=300)
plt.show()
