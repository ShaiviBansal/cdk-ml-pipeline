import pandas as pd

columns = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"
]

df = pd.read_csv("adult.data", names=columns, sep=", ", engine="python")

print("Shape:", df.shape)
print()
print("Income value counts:")
print(df["income"].value_counts())
print()
print("Missing values per column (as '?'):")
for col in df.columns:
    if df[col].dtype == object:
        missing = (df[col] == "?").sum()
        if missing > 0:
            print(f"  {col}: {missing}")
print()
print(df.head(3))