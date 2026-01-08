import pandas as pd

df = pd.read_csv("data/signs.csv")
print("Total columns:", df.shape[1])
print("Feature columns:", df.shape[1] - 1)
