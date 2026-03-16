import pandas as pd

# load dataset
df = pd.read_csv(r"C:\CMPSC 463\Project-1\rul_hrs.csv")

# use only first 10000 rows
df = df.iloc[:10000]

print("Dataset shape:", df.shape)
print(df.head())