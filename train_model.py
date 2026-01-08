import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

DATA_PATH = "data/signs.csv"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "signbank_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\nSamples per label:")
print(df["label"].value_counts())

X = df.drop("label", axis=1)
y = df["label"]

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)
model.fit(X, y)

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved")
MODEL_PATH = os.path.join(MODEL_DIR, "signbank_model.pkl")
