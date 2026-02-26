import pandas as pd

print("Loading large dataset...")

df = pd.read_csv(
    "model/training.csv",
    encoding="ISO-8859-1",
    header=None
)

print("Original shape:", df.shape)

df_small = df.sample(5000)

df_small = df_small[[5]]
df_small.columns = ["tweet"]

df_small.to_csv("small_dataset.csv", index=False)

print("Small dataset created successfully!")
print("New shape:", df_small.shape)