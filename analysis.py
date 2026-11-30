
import pandas as pd

file_path = "Data/steam_games.csv"

columns = pd.read_csv(file_path, nrows=0).columns.tolist()
columns[7:8] = ["Discount", "DLC count"]

df = pd.read_csv(file_path, names=columns, header=0)

df["Pricing Category"] = df["Price"].apply(
    lambda price: "Free" if price == 0 else "Paid"
)

print("Number of games in each category:")
print(df["Pricing Category"].value_counts())

print("\nPercentage of games in each category:")
print(df["Pricing Category"].value_counts(normalize=True) * 100)

print("\nPeak CCU statistics by pricing category:")
print(
    df.groupby("Pricing Category")["Peak CCU"]
    .agg(["count", "mean", "median", "std", "min", "max"])
)

print("\nGames with zero Peak CCU:")
print(df.groupby("Pricing Category")["Peak CCU"].apply(
    lambda group: (group == 0).sum()
))

print("\nAverage positive and negative reviews by category:")
print(
    df.groupby("Pricing Category")[["Positive", "Negative"]]
    .mean()
)
